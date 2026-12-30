// [[Rcpp::depends(RcppArmadillo)]]
// [[Rcpp::plugins(cpp17)]]
#include <RcppArmadillo.h>
#include <Rmath.h>
#include <thismatrix/format.h>
#include "blas_internal.h"
#include "thread_utils.h"

#include <algorithm>
#include <atomic>
#include <array>
#include <map>
#include <unordered_map>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <exception>
#include <stdexcept>
#include <utility>
#include <type_traits>
#include <climits>
#include <memory>
#include <mutex>
#include <numeric>
#include <string>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#ifndef _WIN32
#include <errno.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#else
#include <direct.h>
#include <io.h>
#include <sys/stat.h>
#endif

using namespace Rcpp;

namespace thismatrix_disk {

inline std::string join_path(const std::string& dir, const std::string& name) {
  if (dir.empty()) return name;
  const char last = dir.back();
  if (last == '/' || last == '\\') return dir + name;
  return dir + "/" + name;
}

inline void ensure_dir(const std::string& dir) {
#ifdef _WIN32
  _mkdir(dir.c_str());
#else
  ::mkdir(dir.c_str(), 0755);
#endif
}

inline void encode_varint32_ptr(uint32_t v, uint8_t*& out) {
#if defined(__GNUC__) || defined(__clang__)
  if (__builtin_expect(v < 0x80U, 1)) {
    *out++ = static_cast<uint8_t>(v);
    return;
  }
#else
  if (v < 0x80U) {
    *out++ = static_cast<uint8_t>(v);
    return;
  }
#endif
  while (v >= 0x80U) {
    *out++ = static_cast<uint8_t>((v & 0x7FU) | 0x80U);
    v >>= 7;
  }
  *out++ = static_cast<uint8_t>(v);
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((noinline))
#endif
inline uint32_t decode_varint32_slow(uint32_t first_byte, const uint8_t*& ptr,
                                     const uint8_t* end) {
  uint32_t res = first_byte & 0x7FU;
  int shift = 7;
  while (true) {
    if (ptr >= end || shift >= 35) {
      throw std::runtime_error("DiskMatrix: malformed varint stream");
    }
    const uint32_t b = *ptr++;
    if ((shift == 28 && b > 15U) || b == 0U) {
      throw std::runtime_error("DiskMatrix: invalid uint32 varint");
    }
    res |= (b & 0x7FU) << shift;
    if (b < 0x80U) return res;
    shift += 7;
  }
}

inline uint32_t decode_varint32(const uint8_t*& ptr, const uint8_t* end) {
#if defined(__GNUC__) || defined(__clang__)
  if (__builtin_expect(ptr >= end, 0)) {
#else
  if (ptr >= end) {
#endif
    throw std::runtime_error(
        "DiskMatrix: unexpected EOF while decoding varint");
  }
  const uint32_t b = *ptr++;
#if defined(__GNUC__) || defined(__clang__)
  if (__builtin_expect(b < 0x80U, 1)) return b;
  if (__builtin_expect(ptr < end, 1)) {
    const uint32_t b2 = *ptr;
    if (__builtin_expect(b2 < 0x80U, 1)) {
      ++ptr;
      if (__builtin_expect(b2 == 0U, 0)) {
        throw std::runtime_error("DiskMatrix: invalid uint32 varint");
      }
      return (b & 0x7FU) | (b2 << 7);
    }
  }
#else
  if (b < 0x80U) return b;
  if (ptr < end) {
    const uint32_t b2 = *ptr;
    if (b2 < 0x80U) {
      ++ptr;
      if (b2 == 0U) {
        throw std::runtime_error("DiskMatrix: invalid uint32 varint");
      }
      return (b & 0x7FU) | (b2 << 7);
    }
  }
#endif
  return decode_varint32_slow(b, ptr, end);
}

inline uint32_t parse_dtype(const std::string& dtype_str) {
  if (dtype_str == "uint32") return kDtypeUint32;
  if (dtype_str == "float32") return kDtypeFloat32;
  if (dtype_str == "float64") return kDtypeFloat64;
  throw std::runtime_error(
      "DiskMatrix: dtype must be 'uint32', 'float32', or 'float64'");
  return kDtypeFloat64;
}

inline std::string dtype_to_string(uint32_t dtype) {
  if (dtype == kDtypeUint32) return "uint32";
  if (dtype == kDtypeFloat32) return "float32";
  return "float64";
}

using File = std::unique_ptr<std::FILE, decltype(&std::fclose)>;

inline bool file_seek64(std::FILE* fp, int64_t offset, int origin) {
#ifdef _WIN32
  return _fseeki64(fp, static_cast<__int64>(offset), origin) == 0;
#else
  return ::fseeko(fp, static_cast<off_t>(offset), origin) == 0;
#endif
}

inline int64_t file_tell64(std::FILE* fp) {
#ifdef _WIN32
  return static_cast<int64_t>(_ftelli64(fp));
#else
  return static_cast<int64_t>(::ftello(fp));
#endif
}

inline void close_output(std::FILE* fp) {
  const bool failed = std::fflush(fp) != 0 || std::ferror(fp);
  if (std::fclose(fp) != 0 || failed) {
    throw std::runtime_error("DiskMatrix: failed to flush binary output");
  }
}

inline void write_exact(std::FILE* fp, const void* buf, std::size_t nbytes,
                        const char* ctx) {
  if (nbytes == 0) return;
  if (std::fwrite(buf, 1, nbytes, fp) != nbytes) {
    throw std::runtime_error(std::string(ctx) +
                             ": failed to write binary output");
  }
}

inline void read_exact(std::FILE* fp, void* buf, std::size_t nbytes,
                       const char* ctx) {
  if (nbytes == 0) return;
  if (std::fread(buf, 1, nbytes, fp) != nbytes) {
    throw std::runtime_error(std::string(ctx) +
                             ": failed to read binary input");
  }
}

inline void write_lines_file(const std::string& path,
                             const CharacterVector& vec) {
  File output(std::fopen(path.c_str(), "wb"), &std::fclose);
  std::FILE* fp = output.get();
  if (!fp) {
    throw std::runtime_error(
        "DiskMatrix: failed to open name file for writing: " + path);
  }
  constexpr std::size_t kBufLimit = 1ULL << 20;
  std::vector<char> buf;
  buf.reserve(kBufLimit);
  for (R_xlen_t k = 0; k < vec.size(); ++k) {
    SEXP elt = STRING_ELT(vec, k);
    if (elt != NA_STRING) {
      const char* s = CHAR(elt);
      const std::size_t len = static_cast<std::size_t>(Rf_length(elt));
      if (buf.size() + len + 1 > kBufLimit && !buf.empty()) {
        write_exact(fp, buf.data(), buf.size(), "writer(names)");
        buf.clear();
      }
      if (len >= kBufLimit) {
        write_exact(fp, s, len, "writer(names)");
        const char nl = '\n';
        write_exact(fp, &nl, 1, "writer(names)");
        continue;
      }
      buf.insert(buf.end(), s, s + len);
    } else if (buf.size() + 1 > kBufLimit && !buf.empty()) {
      write_exact(fp, buf.data(), buf.size(), "writer(names)");
      buf.clear();
    }
    buf.push_back('\n');
  }
  if (!buf.empty()) {
    write_exact(fp, buf.data(), buf.size(), "writer(names)");
  }
  close_output(output.release());
}

inline CharacterVector read_lines_file(const std::string& path) {
  File input(std::fopen(path.c_str(), "rb"), &std::fclose);
  std::FILE* fp = input.get();
  if (!fp) return CharacterVector(0);
  if (!file_seek64(fp, 0, SEEK_END)) return CharacterVector(0);
  const int64_t fsz = file_tell64(fp);
  if (fsz <= 0) return CharacterVector(0);
  if (!file_seek64(fp, 0, SEEK_SET)) return CharacterVector(0);
  const std::size_t sz = static_cast<std::size_t>(fsz);
  std::vector<char> raw(sz);
  read_exact(fp, raw.data(), sz, "reader(names)");

  const char* p = raw.data();
  const char* end = p + sz;
  std::size_t n_lines = 0;
  for (const char* q = p; q < end;) {
    const char* nl = static_cast<const char*>(
        std::memchr(q, '\n', static_cast<std::size_t>(end - q)));
    ++n_lines;
    if (!nl) break;
    q = nl + 1;
  }

  CharacterVector out(static_cast<R_xlen_t>(n_lines));
  R_xlen_t idx = 0;
  for (const char* q = p; q < end;) {
    const char* nl = static_cast<const char*>(
        std::memchr(q, '\n', static_cast<std::size_t>(end - q)));
    const char* line_end = nl ? nl : end;
    if (line_end > q && *(line_end - 1) == '\r') --line_end;
    SET_STRING_ELT(out, idx++,
                   Rf_mkCharLenCE(q, static_cast<int>(line_end - q), CE_UTF8));
    if (!nl) break;
    q = nl + 1;
  }
  return out;
}

class ParallelFileReader {
 public:
  explicit ParallelFileReader(const std::string& path, int max_threads = 0)
      : path_(path) {
#ifndef _WIN32
    (void)max_threads;
    fd_ = ::open(path.c_str(), O_RDONLY);
    if (fd_ < 0) {
      throw std::runtime_error("DiskMatrix: failed to open " + path);
    }
#else
    const int cap = std::max(
        1, std::max(max_threads, thismatrix_parallel::max_available_threads()));
    handles_.resize(static_cast<std::size_t>(cap), nullptr);
#endif
  }

  ~ParallelFileReader() {
#ifndef _WIN32
    if (fd_ >= 0) ::close(fd_);
#else
    for (auto fp : handles_)
      if (fp) std::fclose(fp);
#endif
  }

  ParallelFileReader(const ParallelFileReader&) = delete;
  ParallelFileReader& operator=(const ParallelFileReader&) = delete;

  void pread_exact(uint64_t offset, void* dst, std::size_t nbytes,
                   int tid = 0) const {
    if (nbytes == 0) return;
#ifndef _WIN32
    (void)tid;
    if (offset > static_cast<uint64_t>(std::numeric_limits<off_t>::max()) ||
        nbytes >
            static_cast<uint64_t>(std::numeric_limits<off_t>::max()) - offset) {
      throw std::runtime_error("DiskMatrix: offset exceeds platform limit");
    }
    uint8_t* p = static_cast<uint8_t*>(dst);
    std::size_t rem = nbytes;
    uint64_t off = offset;
    while (rem > 0) {
      ssize_t got =
          ::pread(fd_, p, std::min(rem, static_cast<std::size_t>(1) << 30),
                  static_cast<off_t>(off));
      if (got < 0) {
        if (errno == EINTR) continue;
        throw std::runtime_error("DiskMatrix: pread error on " + path_);
      }
      if (got == 0) {
        throw std::runtime_error("DiskMatrix: unexpected EOF on " + path_);
      }
      p += static_cast<std::size_t>(got);
      off += static_cast<uint64_t>(got);
      rem -= static_cast<std::size_t>(got);
    }
#else
    const std::size_t slot = static_cast<std::size_t>(std::max(0, tid));
    auto& fp = handles_.at(slot);
    if (!fp) {
      fp = std::fopen(path_.c_str(), "rb");
      if (!fp) {
        throw std::runtime_error("DiskMatrix: failed to open " + path_);
      }
      std::setvbuf(fp, nullptr, _IONBF, 0);
    }
    if (_fseeki64(fp, static_cast<__int64>(offset), SEEK_SET) != 0) {
      throw std::runtime_error("DiskMatrix: seek error on " + path_);
    }
    uint8_t* p = static_cast<uint8_t*>(dst);
    std::size_t rem = nbytes;
    while (rem > 0) {
      const std::size_t chunk =
          std::min(rem, static_cast<std::size_t>(1) << 30);
      const std::size_t got = std::fread(p, 1, chunk, fp);
      if (got == 0) {
        throw std::runtime_error("DiskMatrix: short read on " + path_);
      }
      p += got;
      rem -= got;
    }
#endif
  }

 private:
  std::string path_;
#ifndef _WIN32
  int fd_ = -1;
#else
  mutable std::vector<std::FILE*> handles_;
#endif
};

struct DiskMeta {
  std::string dir;
  FileHeader hdr;
  std::vector<BlockMeta> blocks;
  std::vector<uint32_t> col_nnz;
  uint64_t min_data_end = 0;
};

struct FileStamp {
  bool ok = false;
  uint64_t size = 0;
  int64_t mtime_sec = 0;
  int64_t mtime_nsec = 0;
  bool operator==(const FileStamp& o) const {
    return ok && o.ok && size == o.size && mtime_sec == o.mtime_sec &&
           mtime_nsec == o.mtime_nsec;
  }
};

inline FileStamp get_file_stamp(const std::string& path) {
  FileStamp s;
#ifdef _WIN32
  struct __stat64 st{};
  if (_stat64(path.c_str(), &st) == 0) {
    s.ok = true;
    s.size = static_cast<uint64_t>(st.st_size);
    s.mtime_sec = static_cast<int64_t>(st.st_mtime);
    s.mtime_nsec = 0;
  }
#else
  struct stat st{};
  if (::stat(path.c_str(), &st) == 0) {
    s.ok = true;
    s.size = static_cast<uint64_t>(st.st_size);
#ifdef __APPLE__
    s.mtime_sec = static_cast<int64_t>(st.st_mtimespec.tv_sec);
    s.mtime_nsec = static_cast<int64_t>(st.st_mtimespec.tv_nsec);
#else
    s.mtime_sec = static_cast<int64_t>(st.st_mtim.tv_sec);
    s.mtime_nsec = static_cast<int64_t>(st.st_mtim.tv_nsec);
#endif
  }
#endif
  return s;
}

inline DiskMeta load_disk_meta(const std::string& dir) {
  DiskMeta meta;
  meta.dir = dir;
  auto read_table = [&](const char* name, auto& table, uint64_t count) {
    File f(std::fopen(join_path(dir, name).c_str(), "rb"), &std::fclose);
    if (!f || !file_seek64(f.get(), 0, SEEK_END)) {
      throw std::runtime_error(std::string("DiskMatrix: missing or invalid ") +
                               name);
    }
    const int64_t fsz = file_tell64(f.get());
    const uint64_t bytes =
        count * sizeof(typename std::decay_t<decltype(table)>::value_type);
    if (fsz < 0 || static_cast<uint64_t>(fsz) != bytes ||
        !file_seek64(f.get(), 0, SEEK_SET)) {
      throw std::runtime_error(std::string("DiskMatrix: missing or invalid ") +
                               name);
    }
    table.resize(static_cast<std::size_t>(count));
    if (bytes) {
      read_exact(f.get(), table.data(), static_cast<std::size_t>(bytes), name);
    }
  };
  auto& h = meta.hdr;
  {
    File hf(std::fopen(join_path(dir, "header.bin").c_str(), "rb"),
            &std::fclose);
    if (!hf || std::fread(&h, 1, sizeof(h), hf.get()) != sizeof(h) ||
        (std::memcmp(h.magic, kMagicV1, 8) &&
         std::memcmp(h.magic, kLegacyMagicV1, 8)) ||
        h.version != kFormatVersion || h.dtype > kDtypeFloat64 ||
        h.codec != kCodecDeltaVarint || h.block_cols == 0 ||
        h.block_cols > INT_MAX || h.nrow > INT_MAX || h.ncol > INT_MAX ||
        h.n_blocks > h.ncol || h.has_stats > 1 || h.nnz > (1ULL << 53)) {
      throw std::runtime_error("DiskMatrix: invalid or unsupported header in " +
                               dir);
    }
  }
  read_table("blocks.idx", meta.blocks, h.n_blocks);
  read_table("colnnz.bin", meta.col_nnz, h.ncol);
  uint64_t column = 0, entries = 0, end = 0;
  for (const auto& block : meta.blocks) {
    const uint64_t n = block.nnz_block;
    const uint64_t limit = std::numeric_limits<int64_t>::max();
    if (block.col_start != column || block.colnnz_offset != column ||
        !block.col_count || block.col_count > h.block_cols ||
        block.col_count > h.ncol - column || block.idx_offset < end ||
        block.idx_offset > limit ||
        block.idx_nbytes > limit - block.idx_offset ||
        block.val_offset < block.idx_offset + block.idx_nbytes ||
        block.val_offset > limit ||
        block.val_nbytes > limit - block.val_offset || block.idx_nbytes < n ||
        block.idx_nbytes > 5 * n ||
        (h.dtype == kDtypeUint32
             ? (block.val_nbytes < n || block.val_nbytes > 5 * n)
             : block.val_nbytes != n * (h.dtype == kDtypeFloat32 ? 4 : 8))) {
      throw std::runtime_error("DiskMatrix: invalid block metadata");
    }
    end = block.val_offset + block.val_nbytes;
    uint64_t total = 0;
    for (uint32_t j = 0; j < block.col_count; ++j) {
      const uint32_t count = meta.col_nnz[column++];
      if (count > h.nrow)
        throw std::runtime_error("DiskMatrix: invalid column size");
      total += count;
    }
    if (total != n) throw std::runtime_error("DiskMatrix: block nnz mismatch");
    entries += n;
  }
  if (column != h.ncol || entries != h.nnz) {
    throw std::runtime_error("DiskMatrix: inconsistent matrix totals");
  }
  const FileStamp data_st = get_file_stamp(join_path(dir, "data.bin"));
  if (!data_st.ok || data_st.size < end) {
    throw std::runtime_error("DiskMatrix: missing or truncated data.bin");
  }
  meta.min_data_end = end;
  return meta;
}

class DiskMetaCache {
 public:
  static DiskMetaCache& instance() {
    static DiskMetaCache cache;
    return cache;
  }

  std::shared_ptr<const DiskMeta> get(const std::string& dir) {
    FileHeader h_cur{};
    bool hdr_ok = false;
    {
      File hf(std::fopen(join_path(dir, "header.bin").c_str(), "rb"),
              &std::fclose);
      if (hf &&
          std::fread(&h_cur, 1, sizeof(h_cur), hf.get()) == sizeof(h_cur)) {
        hdr_ok = true;
      }
    }
    const FileStamp s_blk = get_file_stamp(join_path(dir, "blocks.idx"));
    const FileStamp s_cn = get_file_stamp(join_path(dir, "colnnz.bin"));
    const FileStamp s_dat = get_file_stamp(join_path(dir, "data.bin"));

    if (hdr_ok && s_blk.ok && s_cn.ok && s_dat.ok) {
      std::lock_guard<std::mutex> lk(mu_);
      for (std::size_t i = 0; i < entries_.size(); ++i) {
        auto& e = entries_[i];
        if (e.dir == dir &&
            std::memcmp(&e.meta->hdr, &h_cur, sizeof(FileHeader)) == 0 &&
            e.s_blk == s_blk && e.s_cn == s_cn &&
            s_dat.size >= e.meta->min_data_end) {
          auto res = e.meta;
          if (i + 1 < entries_.size()) {
            Entry tmp = std::move(e);
            entries_.erase(entries_.begin() + static_cast<std::ptrdiff_t>(i));
            entries_.push_back(std::move(tmp));
          }
          return res;
        }
      }
    }

    auto fresh = std::make_shared<DiskMeta>(load_disk_meta(dir));
    const FileStamp s_blk2 = get_file_stamp(join_path(dir, "blocks.idx"));
    const FileStamp s_cn2 = get_file_stamp(join_path(dir, "colnnz.bin"));
    if (s_blk2.ok && s_cn2.ok) {
      std::lock_guard<std::mutex> lk(mu_);
      for (auto it = entries_.begin(); it != entries_.end(); ++it) {
        if (it->dir == dir) {
          entries_.erase(it);
          break;
        }
      }
      if (entries_.size() >= 16) {
        entries_.erase(entries_.begin());
      }
      entries_.push_back(Entry{dir, s_blk2, s_cn2, fresh});
    }
    return fresh;
  }

  void invalidate(const std::string& dir) {
    std::lock_guard<std::mutex> lk(mu_);
    for (auto it = entries_.begin(); it != entries_.end(); ++it) {
      if (it->dir == dir) {
        entries_.erase(it);
        break;
      }
    }
  }

 private:
  struct Entry {
    std::string dir;
    FileStamp s_blk;
    FileStamp s_cn;
    std::shared_ptr<const DiskMeta> meta;
  };
  std::mutex mu_;
  std::vector<Entry> entries_;
};

inline std::shared_ptr<const DiskMeta> get_disk_meta(const std::string& dir) {
  return DiskMetaCache::instance().get(dir);
}

inline void invalidate_disk_meta(const std::string& dir) {
  DiskMetaCache::instance().invalidate(dir);
}

struct CachedStats {
  std::vector<double> col_sums;
  std::vector<uint32_t> col_pos_nnz;
  std::vector<double> row_sums;
  std::vector<double> row_mean;
  std::vector<double> row_m2;
  std::vector<uint64_t> row_nnz;
  std::vector<uint64_t> row_pos_nnz;
};

inline CachedStats load_cached_stats(const DiskMeta& meta) {
  if (!meta.hdr.has_stats) {
    throw std::runtime_error("DiskMatrix: stats.bin not present");
  }
  CachedStats st;
  const std::size_t nr = static_cast<std::size_t>(meta.hdr.nrow);
  const std::size_t nc = static_cast<std::size_t>(meta.hdr.ncol);
  st.col_sums.resize(nc);
  st.col_pos_nnz.resize(nc);
  st.row_sums.resize(nr);
  st.row_mean.resize(nr);
  st.row_m2.resize(nr);
  st.row_nnz.resize(nr);
  st.row_pos_nnz.resize(nr);

  File stats(std::fopen(join_path(meta.dir, "stats.bin").c_str(), "rb"),
             &std::fclose);
  std::FILE* fp = stats.get();
  if (!fp) {
    throw std::runtime_error("DiskMatrix: failed to open stats.bin in " +
                             meta.dir);
  }
  read_exact(fp, st.col_sums.data(), nc * sizeof(double), "stats(col_sums)");
  read_exact(fp, st.col_pos_nnz.data(), nc * sizeof(uint32_t),
             "stats(col_pos_nnz)");
  read_exact(fp, st.row_sums.data(), nr * sizeof(double), "stats(row_sums)");
  read_exact(fp, st.row_mean.data(), nr * sizeof(double), "stats(row_mean)");
  read_exact(fp, st.row_m2.data(), nr * sizeof(double), "stats(row_m2)");
  read_exact(fp, st.row_nnz.data(), nr * sizeof(uint64_t), "stats(row_nnz)");
  read_exact(fp, st.row_pos_nnz.data(), nr * sizeof(uint64_t),
             "stats(row_pos_nnz)");
  if (nc > 0) {
    for (std::size_t r = 0; r < nr; ++r) {
      if (std::isfinite(st.row_sums[r])) st.row_mean[r] = st.row_sums[r] / nc;
    }
  }
  return st;
}

inline void decode_block_direct_dgc(const DiskMeta& meta,
                                    const ParallelFileReader& reader,
                                    std::size_t block_id,
                                    std::vector<uint8_t>& raw_idx,
                                    std::vector<uint8_t>& raw_val, int* dst_r,
                                    double* dst_v, int tid = 0) {
  const BlockMeta& bm = meta.blocks[block_id];
  const uint32_t nc = bm.col_count;
  const uint32_t nnz = bm.nnz_block;
  const uint64_t nr = meta.hdr.nrow;
  if (nnz == 0) return;

  const std::size_t idx_sz = static_cast<std::size_t>(bm.idx_nbytes);
  const std::size_t val_sz = static_cast<std::size_t>(bm.val_nbytes);
  const bool contiguous = (bm.val_offset == bm.idx_offset + bm.idx_nbytes);
  const uint8_t* ip = nullptr;
  const uint8_t* iend = nullptr;
  const uint8_t* vp = nullptr;
  const uint8_t* vend = nullptr;

  if (contiguous) {
    raw_idx.resize(idx_sz + val_sz);
    reader.pread_exact(bm.idx_offset, raw_idx.data(), idx_sz + val_sz, tid);
    ip = raw_idx.data();
    iend = ip + idx_sz;
    vp = iend;
    vend = vp + val_sz;
  } else {
    raw_idx.resize(idx_sz);
    reader.pread_exact(bm.idx_offset, raw_idx.data(), idx_sz, tid);
    ip = raw_idx.data();
    iend = ip + idx_sz;
    raw_val.resize(val_sz);
    reader.pread_exact(bm.val_offset, raw_val.data(), val_sz, tid);
    vp = raw_val.data();
    vend = vp + val_sz;
  }

  uint32_t pos = 0;
  for (uint32_t c = 0; c < nc; ++c) {
    const uint32_t cnt = meta.col_nnz[bm.col_start + c];
    if (cnt == 0) continue;
    uint32_t r = decode_varint32(ip, iend);
    if (r >= nr) {
      throw std::runtime_error("DiskMatrix: decoded row index out of bounds");
    }
    dst_r[pos++] = static_cast<int>(r);
    for (uint32_t q = 1; q < cnt; ++q) {
      const uint32_t delta = decode_varint32(ip, iend);
      if (delta >= nr - r - 1) {
        throw std::runtime_error("DiskMatrix: decoded row delta out of bounds");
      }
      r += delta + 1U;
      dst_r[pos++] = static_cast<int>(r);
    }
  }
  if (pos != nnz) {
    throw std::runtime_error("DiskMatrix: corrupt block nnz mismatch");
  }
  if (ip != iend) throw std::runtime_error("DiskMatrix: excess index bytes");

  if (meta.hdr.dtype == kDtypeUint32) {
    for (uint32_t k = 0; k < nnz; ++k) {
      dst_v[k] = static_cast<double>(decode_varint32(vp, vend));
    }
    if (vp != vend) throw std::runtime_error("DiskMatrix: excess value bytes");
  } else if (meta.hdr.dtype == kDtypeFloat32) {
    if (val_sz != static_cast<std::size_t>(nnz) * sizeof(float)) {
      throw std::runtime_error("DiskMatrix: corrupt float32 value stream");
    }
    for (uint32_t k = 0; k < nnz; ++k) {
      float fv;
      std::memcpy(&fv, vp + static_cast<std::size_t>(k) * sizeof(float),
                  sizeof(float));
      dst_v[k] = static_cast<double>(fv);
    }
  } else {
    if (val_sz != static_cast<std::size_t>(nnz) * sizeof(double)) {
      throw std::runtime_error("DiskMatrix: corrupt float64 value stream");
    }
    std::memcpy(dst_v, vp, val_sz);
  }
}

struct DecodedBlockCompact {
  std::vector<uint32_t> col_ptr;
  std::vector<uint32_t> row_idx;
  std::vector<uint32_t> val_u32;
  std::vector<float> val_f32;
  std::vector<double> val_f64;
  uint32_t dtype = kDtypeUint32;

  inline double val_at(uint32_t k) const {
    if (dtype == kDtypeUint32) return static_cast<double>(val_u32[k]);
    if (dtype == kDtypeFloat32) return static_cast<double>(val_f32[k]);
    return val_f64[k];
  }
};

inline void decode_block_compact(const DiskMeta& meta,
                                 const ParallelFileReader& reader,
                                 std::size_t block_id,
                                 std::vector<uint8_t>& raw_idx,
                                 std::vector<uint8_t>& raw_val,
                                 DecodedBlockCompact& out, int tid = 0,
                                 uint32_t max_col = UINT32_MAX,
                                 const int* selected = nullptr) {
  const BlockMeta& bm = meta.blocks[block_id];
  const uint32_t nc = bm.col_count;
  const uint32_t nnz = bm.nnz_block;
  const uint64_t nr = meta.hdr.nrow;
  const uint32_t decode_cols = (max_col < nc) ? (max_col + 1U) : nc;
  const bool full_block = (decode_cols == nc);

  out.dtype = meta.hdr.dtype;
  out.col_ptr.resize(static_cast<std::size_t>(decode_cols) + 1);
  out.col_ptr[0] = 0;
  for (uint32_t c = 0; c < decode_cols; ++c) {
    out.col_ptr[c + 1] = out.col_ptr[c] + meta.col_nnz[bm.col_start + c];
  }
  const uint32_t decode_nnz = out.col_ptr[decode_cols];
  if (full_block && decode_nnz != nnz) {
    throw std::runtime_error("DiskMatrix: corrupt block nnz mismatch");
  }
  const bool project = selected && out.dtype == kDtypeUint32;
  if (project) {
    out.row_idx.clear();
    out.val_u32.clear();
  } else {
    out.row_idx.resize(decode_nnz);
  }
  if (out.dtype == kDtypeUint32) {
    if (!project) out.val_u32.resize(decode_nnz);
  } else if (out.dtype == kDtypeFloat32) {
    out.val_f32.resize(decode_nnz);
  } else {
    out.val_f64.resize(decode_nnz);
  }
  if (decode_nnz == 0) return;

  const std::size_t idx_sz = static_cast<std::size_t>(bm.idx_nbytes);
  const std::size_t val_need_sz =
      (out.dtype == kDtypeUint32)
          ? static_cast<std::size_t>(bm.val_nbytes)
          : (static_cast<std::size_t>(decode_nnz) *
             (out.dtype == kDtypeFloat32 ? sizeof(float) : sizeof(double)));
  const bool contiguous = (bm.val_offset == bm.idx_offset + bm.idx_nbytes);
  const uint8_t* ip = nullptr;
  const uint8_t* iend = nullptr;
  const uint8_t* vp = nullptr;
  const uint8_t* vend = nullptr;

  if (contiguous && (full_block || out.dtype == kDtypeUint32)) {
    const std::size_t val_sz = static_cast<std::size_t>(bm.val_nbytes);
    raw_idx.resize(idx_sz + val_sz);
    reader.pread_exact(bm.idx_offset, raw_idx.data(), idx_sz + val_sz, tid);
    ip = raw_idx.data();
    iend = ip + idx_sz;
    vp = iend;
    vend = vp + val_sz;
  } else {
    raw_idx.resize(idx_sz);
    reader.pread_exact(bm.idx_offset, raw_idx.data(), idx_sz, tid);
    ip = raw_idx.data();
    iend = ip + idx_sz;
    raw_val.resize(val_need_sz);
    reader.pread_exact(bm.val_offset, raw_val.data(), val_need_sz, tid);
    vp = raw_val.data();
    vend = vp + val_need_sz;
  }

  if (project) {
    for (uint32_t c = 0; c < decode_cols; ++c) {
      const uint32_t count = meta.col_nnz[bm.col_start + c];
      uint32_t r = 0;
      for (uint32_t k = 0; k < count; ++k) {
        const uint32_t delta = decode_varint32(ip, iend);
        if (k == 0) {
          if (delta >= nr)
            throw std::runtime_error("DiskMatrix: decoded row index out of bounds");
          r = delta;
        } else {
          if (delta >= nr - r - 1)
            throw std::runtime_error("DiskMatrix: decoded row delta out of bounds");
          r += delta + 1U;
        }
        const uint32_t value = decode_varint32(vp, vend);
        if (selected[r] >= 0) {
          out.row_idx.push_back(r);
          out.val_u32.push_back(value);
        }
      }
      out.col_ptr[c + 1] = static_cast<uint32_t>(out.row_idx.size());
    }
    if (full_block && ip != iend)
      throw std::runtime_error("DiskMatrix: excess index bytes");
    if (full_block && vp != vend)
      throw std::runtime_error("DiskMatrix: excess value bytes");
    return;
  }

  uint32_t* dst_r = out.row_idx.data();
  for (uint32_t c = 0; c < decode_cols; ++c) {
    const uint32_t k0 = out.col_ptr[c];
    const uint32_t k1 = out.col_ptr[c + 1];
    if (k0 == k1) continue;
    uint32_t r = decode_varint32(ip, iend);
    if (r >= nr) {
      throw std::runtime_error("DiskMatrix: decoded row index out of bounds");
    }
    dst_r[k0] = r;
    for (uint32_t k = k0 + 1; k < k1; ++k) {
      const uint32_t delta = decode_varint32(ip, iend);
      if (delta >= nr - r - 1) {
        throw std::runtime_error("DiskMatrix: decoded row delta out of bounds");
      }
      r += delta + 1U;
      dst_r[k] = r;
    }
  }
  if (full_block && ip != iend)
    throw std::runtime_error("DiskMatrix: excess index bytes");

  if (out.dtype == kDtypeUint32) {
    uint32_t* dst_v = out.val_u32.data();
    uint32_t k = 0;
    while (decode_nnz - k >= 8 && vend - vp >= 8) {
      uint64_t bytes;
      std::memcpy(&bytes, vp, sizeof(bytes));
      if ((bytes & UINT64_C(0x8080808080808080)) == 0) {
        for (unsigned j = 0; j < 8; ++j) dst_v[k + j] = vp[j];
        vp += 8;
        k += 8;
      } else {
        for (unsigned j = 0; j < 8; ++j) dst_v[k++] = decode_varint32(vp, vend);
      }
    }
    while (k < decode_nnz) dst_v[k++] = decode_varint32(vp, vend);
    if (full_block && vp != vend)
      throw std::runtime_error("DiskMatrix: excess value bytes");
  } else if (out.dtype == kDtypeFloat32) {
    if (static_cast<std::size_t>(vend - vp) <
        static_cast<std::size_t>(decode_nnz) * sizeof(float)) {
      throw std::runtime_error("DiskMatrix: corrupt float32 value stream");
    }
    std::memcpy(out.val_f32.data(), vp,
                static_cast<std::size_t>(decode_nnz) * sizeof(float));
  } else {
    if (static_cast<std::size_t>(vend - vp) <
        static_cast<std::size_t>(decode_nnz) * sizeof(double)) {
      throw std::runtime_error("DiskMatrix: corrupt float64 value stream");
    }
    std::memcpy(out.val_f64.data(), vp,
                static_cast<std::size_t>(decode_nnz) * sizeof(double));
  }
}

inline double apply_transform(double v, int transform_code, double cscale) {
  if (transform_code == kTransformNone) return v;
  if (transform_code == kTransformPositive)
    return v > 0 && cscale > 0 ? 1.0 : 0.0;
  if (v == 0.0 || cscale == 0.0) return 0.0;
  if (transform_code == kTransformLog1pNorm) return std::log1p(v * cscale);
  if (transform_code == kTransformRcNorm) return v * cscale;
  return v;
}

inline double lsi_tfidf_val(double x, double inv_col_sum, double idf_val,
                            int method, double scale_factor) {
  if (x == 0.0 || !std::isfinite(x) || idf_val <= 0.0 ||
      !std::isfinite(idf_val))
    return 0.0;
  double val = 0.0;
  if (method == 1) {
    if (inv_col_sum <= 0.0) return 0.0;
    val = std::log1p((x * inv_col_sum) * idf_val * scale_factor);
  } else if (method == 2) {
    if (inv_col_sum <= 0.0) return 0.0;
    val = (x * inv_col_sum) * idf_val;
  } else if (method == 3) {
    if (inv_col_sum <= 0.0) return 0.0;
    val = std::log1p((x * inv_col_sum) * scale_factor) * idf_val;
  } else {
    val = x * idf_val;
  }
  return std::isfinite(val) ? val : 0.0;
}

struct EntryTransform {
  const double* idf = nullptr;
  double factor = 1.0;
  int code;

  EntryTransform(int transform, const NumericVector& scales, uint32_t rows)
      : code(transform) {
    if (code != kTransformTfidf) return;
    SEXP weights = scales.attr("idf");
    SEXP scale = scales.attr("scale_factor");
    if (TYPEOF(weights) != REALSXP || XLENGTH(weights) != rows ||
        TYPEOF(scale) != REALSXP || XLENGTH(scale) != 1)
      throw std::runtime_error("Invalid TF-IDF view");
    idf = REAL(weights);
    factor = REAL(scale)[0];
    if (!(factor > 0.0) || !std::isfinite(factor))
      throw std::runtime_error("Invalid TF-IDF scale");
  }

  inline double operator()(double value, double cs, uint32_t row) const {
    if (code != kTransformTfidf) return apply_transform(value, code, cs);
    return cs > 0.0 ? lsi_tfidf_val(value, 1.0 / cs, idf[row], 1, factor) : 0.0;
  }
};

struct CountLogTable {
  static constexpr uint32_t size = 16;
  double logs[size];
  double linear[size];

  CountLogTable(double scale, bool with_linear) {
    for (uint32_t i = 0; i < size; ++i) {
      logs[i] = apply_transform(i, kTransformLog1pNorm, scale);
      if (with_linear) linear[i] = std::expm1(logs[i]);
    }
  }
};

struct BlockColSelection {
  std::size_t block_id;
  uint32_t max_col = 0;
  std::vector<std::pair<uint32_t, int>> cols;
};

inline std::vector<BlockColSelection> build_block_col_plan(
    const DiskMeta& meta, const IntegerVector& col_idx, int& view_ncol) {
  const std::size_t n_blocks = meta.blocks.size();
  const uint64_t base_ncol = meta.hdr.ncol;
  std::vector<BlockColSelection> plan;

  if (col_idx.size() == 1 && col_idx[0] == 0) {
    view_ncol = 0;
    return plan;
  }
  if (col_idx.size() > INT_MAX)
    throw std::runtime_error("DiskMatrix: too many columns");
  if (col_idx.size() == 0) {
    view_ncol = static_cast<int>(base_ncol);
    plan.reserve(n_blocks);
    for (std::size_t b = 0; b < n_blocks; ++b) {
      BlockColSelection sel;
      sel.block_id = b;
      const uint32_t nc = meta.blocks[b].col_count;
      const uint64_t cs = meta.blocks[b].col_start;
      sel.max_col = nc > 0 ? (nc - 1U) : 0U;
      sel.cols.reserve(nc);
      for (uint32_t c = 0; c < nc; ++c) {
        sel.cols.emplace_back(c, static_cast<int>(cs + c));
      }
      plan.push_back(std::move(sel));
    }
    return plan;
  }

  view_ncol = static_cast<int>(col_idx.size());
  if (view_ncol == 0 || n_blocks == 0) return plan;

  std::vector<std::vector<std::pair<uint32_t, int>>> by_block(n_blocks);
  std::vector<uint32_t> block_max_col(n_blocks, 0U);
  const uint32_t bc = meta.hdr.block_cols;
  for (int out_c = 0; out_c < view_ncol; ++out_c) {
    const int ci = col_idx[out_c];
    if (ci == NA_INTEGER || ci < 1 || static_cast<uint64_t>(ci) > base_ncol) {
      throw std::runtime_error("DiskMatrix: column index out of bounds");
    }
    const uint64_t c0 = static_cast<uint64_t>(ci - 1);
    std::size_t bid = static_cast<std::size_t>(c0 / bc);
    if (bid >= n_blocks || c0 < meta.blocks[bid].col_start ||
        c0 >= meta.blocks[bid].col_start + meta.blocks[bid].col_count) {
      std::size_t lo = 0, hi = n_blocks;
      while (lo < hi) {
        std::size_t mid = lo + (hi - lo) / 2;
        if (meta.blocks[mid].col_start + meta.blocks[mid].col_count <= c0) {
          lo = mid + 1;
        } else {
          hi = mid;
        }
      }
      if (lo == n_blocks)
        throw std::runtime_error("DiskMatrix: missing column block");
      bid = lo;
    }
    const uint32_t local_c =
        static_cast<uint32_t>(c0 - meta.blocks[bid].col_start);
    if (local_c > block_max_col[bid]) block_max_col[bid] = local_c;
    by_block[bid].emplace_back(local_c, out_c);
  }
  for (std::size_t b = 0; b < n_blocks; ++b) {
    if (!by_block[b].empty()) {
      BlockColSelection sel;
      sel.block_id = b;
      sel.max_col = block_max_col[b];
      sel.cols = std::move(by_block[b]);
      plan.push_back(std::move(sel));
    }
  }
  return plan;
}

inline std::vector<std::pair<std::size_t, std::size_t>> build_super_blocks(
    const std::vector<BlockColSelection>& plan,
    std::size_t target_cols = 4096) {
  std::vector<std::pair<std::size_t, std::size_t>> ranges;
  const std::size_t n = plan.size();
  std::size_t i = 0;
  while (i < n) {
    std::size_t j = i;
    std::size_t cols = 0;
    while (j < n && (j == i || cols < target_cols)) {
      cols += plan[j].cols.size();
      ++j;
    }
    ranges.emplace_back(i, j);
    i = j;
  }
  return ranges;
}

struct RowProjection {
  int view_nrow = 0;
  bool identity = true;
  bool has_duplicates = false;
  bool strictly_increasing = true;
  std::vector<int> single_map;
  std::vector<std::vector<int>> multi_map;
};

inline const int* compact_filter(const RowProjection& rp) {
  if (rp.identity || static_cast<std::size_t>(rp.view_nrow) > rp.single_map.size() / 16)
    return nullptr;
  return rp.single_map.data();
}

inline RowProjection build_row_projection(uint64_t base_nrow,
                                          const IntegerVector& row_idx) {
  RowProjection rp;
  if (row_idx.size() == 1 && row_idx[0] == 0) {
    rp.identity = false;
    rp.strictly_increasing = true;
    rp.single_map.assign(base_nrow, -1);
    return rp;
  }
  if (row_idx.size() > INT_MAX)
    throw std::runtime_error("DiskMatrix: too many rows");
  if (row_idx.size() == 0) {
    rp.view_nrow = static_cast<int>(base_nrow);
    rp.identity = true;
    rp.strictly_increasing = true;
    return rp;
  }
  rp.identity = false;
  rp.view_nrow = static_cast<int>(row_idx.size());
  rp.single_map.assign(static_cast<std::size_t>(base_nrow), -1);
  rp.strictly_increasing = true;
  int prev_ri = 0;
  for (int out_r = 0; out_r < rp.view_nrow; ++out_r) {
    const int ri = row_idx[out_r];
    if (ri == NA_INTEGER || ri < 1 || static_cast<uint64_t>(ri) > base_nrow) {
      throw std::runtime_error("DiskMatrix: row index out of bounds");
    }
    if (out_r > 0 && ri <= prev_ri) {
      rp.strictly_increasing = false;
    }
    prev_ri = ri;
    const std::size_t r0 = static_cast<std::size_t>(ri - 1);
    if (rp.single_map[r0] != -1) {
      rp.has_duplicates = true;
    } else {
      rp.single_map[r0] = out_r;
    }
  }
  if (rp.has_duplicates) {
    rp.strictly_increasing = false;
    rp.multi_map.resize(static_cast<std::size_t>(base_nrow));
    for (int out_r = 0; out_r < rp.view_nrow; ++out_r) {
      rp.multi_map[static_cast<std::size_t>(row_idx[out_r] - 1)].push_back(
          out_r);
    }
  }
  return rp;
}

inline void validate_csc(const IntegerVector& p, const IntegerVector& i,
                         const NumericVector& x, int nr, int nc) {
  if (nr < 0 || nc < 0 || p.size() != static_cast<R_xlen_t>(nc) + 1 ||
      i.size() != x.size() || p[0] != 0 || p[nc] != i.size() ||
      !std::is_sorted(p.begin(), p.end())) {
    throw std::runtime_error("DiskMatrix: invalid CSC pointers");
  }
  const int* pp = INTEGER(p);
  const int* ip = INTEGER(i);
  for (int c = 0; c < nc; ++c) {
    const int k0 = pp[c];
    const int k1 = pp[c + 1];
    int prev_r = -1;
    for (int k = k0; k < k1; ++k) {
      const int r = ip[k];
      if (r == NA_INTEGER || r < 0 || r >= nr || r <= prev_r) {
        throw std::runtime_error(
            "DiskMatrix: CSC row indices must be in bounds and strictly "
            "increasing");
      }
      prev_r = r;
    }
  }
}

inline void validate_map(const IntegerVector& map, int n) {
  if (n < 0 || n > map.size())
    throw std::runtime_error("DiskMatrix: invalid n_kept");
  std::vector<bool> seen(n);
  for (int k : map) {
    if (k == -1) continue;
    if (k < 0 || k >= n || seen[k])
      throw std::runtime_error("DiskMatrix: invalid or duplicate row_map");
    seen[k] = true;
  }
}

#ifdef __SIZEOF_INT128__
__extension__ using tm_u128 = unsigned __int128;

struct RowU128 {
  uint64_t sum = 0;
  uint64_t nnz = 0;
  tm_u128 sum2 = 0;
};
#endif

class DiskMatrixWriter {
 public:
  DiskMatrixWriter(const std::string& dir, uint64_t nrow, uint32_t dtype,
                   uint32_t block_cols)
      : dir_(dir),
        nrow_(nrow),
        dtype_(dtype),
        block_cols_(block_cols == 0 ? 128U : block_cols),
        row_sums_(static_cast<std::size_t>(nrow), 0.0),
        row_mean_(static_cast<std::size_t>(nrow), 0.0),
        row_m2_(static_cast<std::size_t>(nrow), 0.0),
        row_nnz_(static_cast<std::size_t>(nrow), 0),
        row_pos_nnz_(static_cast<std::size_t>(nrow), 0) {
#ifdef __SIZEOF_INT128__
    if (dtype_ == kDtypeUint32) {
      row_u128_.resize(static_cast<std::size_t>(nrow));
    }
#endif
    ensure_dir(dir_);
    data_fp_ = std::fopen(join_path(dir_, "data.bin").c_str(), "wb");
    if (!data_fp_) {
      throw std::runtime_error("DiskMatrix: failed to create data.bin in " +
                               dir_);
    }
    std::setvbuf(data_fp_, nullptr, _IOFBF, 1ULL << 20);
  }

  ~DiskMatrixWriter() {
    if (data_fp_) std::fclose(data_fp_);
  }

  uint64_t nrow() const { return nrow_; }

  void append_csc(const int* p, const int* row_i, const double* val_x,
                  int ncol_chunk, int n_threads) {
    if (finalized_ || !data_fp_) {
      throw std::runtime_error("DiskMatrix writer: already finalized");
    }
    if (ncol_chunk <= 0) return;

    if (ncol_total_ + ncol_chunk > INT_MAX ||
        nnz_total_ + p[ncol_chunk] > (1ULL << 53)) {
      throw std::runtime_error(
          "DiskMatrix: dimensions exceed R representation");
    }
    const int n_sub = 1 + (ncol_chunk - 1) / static_cast<int>(block_cols_);
    struct EncodedBlock {
      uint32_t col_count = 0;
      uint32_t nnz_block = 0;
      std::vector<uint32_t> col_nnz;
      std::vector<uint32_t> col_pos_nnz;
      std::vector<double> col_sums;
      std::vector<uint8_t> idx_bytes;
      std::vector<uint8_t> val_bytes;
    };
    std::vector<EncodedBlock> enc(static_cast<std::size_t>(n_sub));

    const int threads = omp_thread_count(n_threads, n_sub);
    const std::size_t nr = static_cast<std::size_t>(nrow_);

#ifdef __SIZEOF_INT128__
    if (dtype_ == kDtypeUint32) {
      std::vector<std::vector<RowU128>> thr_u128(
          static_cast<std::size_t>(threads));
      std::vector<std::vector<uint64_t>> thr_pos(
          static_cast<std::size_t>(threads));

      thismatrix_parallel::parallel_for_static(
          static_cast<std::size_t>(n_sub), threads,
          [&](int tid, std::size_t sb_beg, std::size_t sb_end) {
            const std::size_t ut = static_cast<std::size_t>(tid);
            auto& t_u128 = thr_u128[ut];
            auto& t_pos = thr_pos[ut];
            t_u128.assign(nr, RowU128{});
            t_pos.assign(nr, 0);
            std::vector<uint8_t> idx_scratch;
            std::vector<uint8_t> val_scratch;

            for (std::size_t sb = sb_beg; sb < sb_end; ++sb) {
              const int c_beg =
                  static_cast<int>(sb) * static_cast<int>(block_cols_);
              const int c_end = c_beg + std::min(ncol_chunk - c_beg,
                                                 static_cast<int>(block_cols_));
              const uint32_t nc = static_cast<uint32_t>(c_end - c_beg);
              EncodedBlock& eb = enc[sb];
              eb.col_count = nc;
              eb.col_nnz.resize(nc);
              eb.col_pos_nnz.resize(nc);
              eb.col_sums.resize(nc);

              const uint32_t nnz_b = static_cast<uint32_t>(p[c_end] - p[c_beg]);
              eb.nnz_block = nnz_b;
              const std::size_t cap_need =
                  static_cast<std::size_t>(nnz_b) * 5U + 16U;
              if (idx_scratch.size() < cap_need) idx_scratch.resize(cap_need);
              if (val_scratch.size() < cap_need) val_scratch.resize(cap_need);
              uint8_t* ip = idx_scratch.data();
              uint8_t* vp = val_scratch.data();

              for (int c = c_beg; c < c_end; ++c) {
                const uint32_t lc = static_cast<uint32_t>(c - c_beg);
                const int k0 = p[c];
                const int k1 = p[c + 1];
                eb.col_nnz[lc] = static_cast<uint32_t>(k1 - k0);
                uint32_t c_pos = 0;
                uint64_t c_sum = 0;
                int prev_r = -1;
                for (int k = k0; k < k1; ++k) {
                  const int r = row_i[k];
                  if (r < 0 || static_cast<uint64_t>(r) >= nrow_ ||
                      r <= prev_r) {
                    throw std::runtime_error(
                        "DiskMatrix writer: CSC rows must be in bounds and "
                        "strictly sorted");
                  }
                  const uint32_t delta =
                      (k == k0) ? static_cast<uint32_t>(r)
                                : static_cast<uint32_t>(r - prev_r - 1);
                  encode_varint32_ptr(delta, ip);
                  prev_r = r;

                  const double v = val_x[k];
                  if (!std::isfinite(v) || v < 0.0 ||
                      v > static_cast<double>(UINT32_MAX)) {
                    throw std::runtime_error(
                        "DiskMatrix writer: uint32 value out of range");
                  }
                  const uint32_t uv = static_cast<uint32_t>(std::round(v));
                  encode_varint32_ptr(uv, vp);
                  c_sum += uv;
                  const std::size_t ur = static_cast<std::size_t>(r);
                  RowU128& acc = t_u128[ur];
                  acc.sum += uv;
                  acc.sum2 +=
                      static_cast<tm_u128>(uv) * static_cast<tm_u128>(uv);
                  ++acc.nnz;
                  if (uv > 0U) {
                    ++c_pos;
                    ++t_pos[ur];
                  }
                }
                eb.col_pos_nnz[lc] = c_pos;
                eb.col_sums[lc] = static_cast<double>(c_sum);
              }
              eb.idx_bytes.assign(idx_scratch.data(), ip);
              eb.val_bytes.assign(val_scratch.data(), vp);
            }
          });

      thismatrix_parallel::parallel_for_static(
          nr, threads, [&](int, std::size_t r_beg, std::size_t r_end) {
            for (std::size_t r = r_beg; r < r_end; ++r) {
              RowU128 cur = row_u128_[r];
              uint64_t cur_pos = row_pos_nnz_[r];
              for (int t = 0; t < threads; ++t) {
                const std::size_t ut = static_cast<std::size_t>(t);
                if (thr_u128[ut].empty()) continue;
                cur.sum += thr_u128[ut][r].sum;
                cur.nnz += thr_u128[ut][r].nnz;
                cur.sum2 += thr_u128[ut][r].sum2;
                cur_pos += thr_pos[ut][r];
              }
              row_u128_[r] = cur;
              row_nnz_[r] = cur.nnz;
              row_pos_nnz_[r] = cur_pos;
            }
          });
    } else
#endif
    {
      std::vector<std::vector<double>> thr_sum(
          static_cast<std::size_t>(threads));
      std::vector<std::vector<double>> thr_mu(
          static_cast<std::size_t>(threads));
      std::vector<std::vector<double>> thr_m2(
          static_cast<std::size_t>(threads));
      std::vector<std::vector<uint64_t>> thr_nnz(
          static_cast<std::size_t>(threads));
      std::vector<std::vector<uint64_t>> thr_pos(
          static_cast<std::size_t>(threads));
      std::vector<double> thr_n(static_cast<std::size_t>(threads), 0.0);

      thismatrix_parallel::parallel_for_static(
          static_cast<std::size_t>(n_sub), threads,
          [&](int tid, std::size_t sb_beg, std::size_t sb_end) {
            const std::size_t ut = static_cast<std::size_t>(tid);
            auto& t_sum = thr_sum[ut];
            auto& t_mu = thr_mu[ut];
            auto& t_m2 = thr_m2[ut];
            auto& t_nnz = thr_nnz[ut];
            auto& t_pos = thr_pos[ut];
            t_sum.assign(nr, 0.0);
            t_mu.assign(nr, 0.0);
            t_m2.assign(nr, 0.0);
            t_nnz.assign(nr, 0);
            t_pos.assign(nr, 0);
            std::vector<double> t_first(nr, 0.0);
            std::vector<uint8_t> t_eq(nr, 1);
            std::vector<uint8_t> idx_scratch;
            std::vector<uint8_t> val_scratch;

            const int col_start_t =
                static_cast<int>(sb_beg) * static_cast<int>(block_cols_);
            int col_end_t = col_start_t;

            for (std::size_t sb = sb_beg; sb < sb_end; ++sb) {
              const int c_beg =
                  static_cast<int>(sb) * static_cast<int>(block_cols_);
              const int c_end = c_beg + std::min(ncol_chunk - c_beg,
                                                 static_cast<int>(block_cols_));
              col_end_t = c_end;
              const uint32_t nc = static_cast<uint32_t>(c_end - c_beg);
              EncodedBlock& eb = enc[sb];
              eb.col_count = nc;
              eb.col_nnz.resize(nc);
              eb.col_pos_nnz.resize(nc);
              eb.col_sums.resize(nc);

              const uint32_t nnz_b = static_cast<uint32_t>(p[c_end] - p[c_beg]);
              eb.nnz_block = nnz_b;
              const std::size_t cap_need =
                  static_cast<std::size_t>(nnz_b) * 5U + 16U;
              if (idx_scratch.size() < cap_need) idx_scratch.resize(cap_need);
              uint8_t* ip = idx_scratch.data();
              uint8_t* vp = nullptr;
              if (dtype_ == kDtypeUint32) {
                if (val_scratch.size() < cap_need) val_scratch.resize(cap_need);
                vp = val_scratch.data();
              } else if (dtype_ == kDtypeFloat32) {
                eb.val_bytes.resize(static_cast<std::size_t>(nnz_b) *
                                    sizeof(float));
              } else {
                eb.val_bytes.resize(static_cast<std::size_t>(nnz_b) *
                                    sizeof(double));
              }

              float* f32_out =
                  dtype_ == kDtypeFloat32
                      ? reinterpret_cast<float*>(eb.val_bytes.data())
                      : nullptr;
              double* f64_out =
                  dtype_ == kDtypeFloat64
                      ? reinterpret_cast<double*>(eb.val_bytes.data())
                      : nullptr;
              std::size_t v_pos = 0;

              for (int c = c_beg; c < c_end; ++c) {
                const uint32_t lc = static_cast<uint32_t>(c - c_beg);
                const int k0 = p[c];
                const int k1 = p[c + 1];
                eb.col_nnz[lc] = static_cast<uint32_t>(k1 - k0);
                uint32_t c_pos = 0;
                double c_sum = 0.0;
                int prev_r = -1;
                for (int k = k0; k < k1; ++k) {
                  const int r = row_i[k];
                  if (r < 0 || static_cast<uint64_t>(r) >= nrow_ ||
                      r <= prev_r) {
                    throw std::runtime_error(
                        "DiskMatrix writer: CSC rows must be in bounds and "
                        "strictly sorted");
                  }
                  const uint32_t delta =
                      (k == k0) ? static_cast<uint32_t>(r)
                                : static_cast<uint32_t>(r - prev_r - 1);
                  encode_varint32_ptr(delta, ip);
                  prev_r = r;

                  double v = val_x[k];
                  if (!std::isfinite(v))
                    throw std::runtime_error(
                        "DiskMatrix writer: non-finite matrix value");
                  if (dtype_ == kDtypeUint32) {
                    if (v < 0 || v > UINT32_MAX)
                      throw std::runtime_error(
                          "DiskMatrix writer: uint32 value out of range");
                    v = std::round(v);
                  } else if (dtype_ == kDtypeFloat32) {
                    if (std::abs(v) > std::numeric_limits<float>::max()) {
                      throw std::runtime_error(
                          "DiskMatrix writer: float32 value out of range");
                    }
                    v = static_cast<float>(v);
                  }
                  c_sum += v;
                  if (v > 0.0) {
                    ++c_pos;
                    ++t_pos[static_cast<std::size_t>(r)];
                  }
                  if (t_nnz[static_cast<std::size_t>(r)] == 0) {
                    t_first[static_cast<std::size_t>(r)] = v;
                  } else if (v != t_first[static_cast<std::size_t>(r)]) {
                    t_eq[static_cast<std::size_t>(r)] = 0;
                  }
                  t_sum[static_cast<std::size_t>(r)] += v;
                  ++t_nnz[static_cast<std::size_t>(r)];

                  if (dtype_ == kDtypeUint32) {
                    encode_varint32_ptr(static_cast<uint32_t>(v), vp);
                  } else if (dtype_ == kDtypeFloat32) {
                    f32_out[v_pos++] = static_cast<float>(v);
                  } else {
                    f64_out[v_pos++] = v;
                  }
                }
                eb.col_pos_nnz[lc] = c_pos;
                eb.col_sums[lc] = c_sum;
              }
              eb.idx_bytes.assign(idx_scratch.data(), ip);
              if (dtype_ == kDtypeUint32) {
                eb.val_bytes.assign(val_scratch.data(), vp);
              }
            }

            const uint64_t nt_u64 =
                static_cast<uint64_t>(col_end_t - col_start_t);
            const double nt = static_cast<double>(nt_u64);
            thr_n[ut] = nt;
            if (nt_u64 == 0) return;
            for (std::size_t r = 0; r < nr; ++r) {
              if (t_nnz[r] == 0)
                t_mu[r] = 0.0;
              else if (t_nnz[r] == nt_u64 && t_eq[r])
                t_mu[r] = t_first[r];
              else
                t_mu[r] = t_sum[r] / nt;
            }
            const int k_beg_t = p[col_start_t];
            const int k_end_t = p[col_end_t];
            for (int k = k_beg_t; k < k_end_t; ++k) {
              const std::size_t r = static_cast<std::size_t>(row_i[k]);
              if (t_nnz[r] == nt_u64 && t_eq[r]) continue;
              double v = val_x[k];
              if (dtype_ == kDtypeUint32)
                v = std::round(v);
              else if (dtype_ == kDtypeFloat32)
                v = static_cast<double>(static_cast<float>(v));
              const double d = v - t_mu[r];
              t_m2[r] += d * d;
            }
            for (std::size_t r = 0; r < nr; ++r) {
              if (t_nnz[r] > 0 && !(t_nnz[r] == nt_u64 && t_eq[r])) {
                const double nzero = nt - static_cast<double>(t_nnz[r]);
                t_m2[r] += t_mu[r] * t_mu[r] * nzero;
              }
            }
          });

      const double base_n = static_cast<double>(ncol_total_);
      thismatrix_parallel::parallel_for_static(
          nr, threads, [&](int, std::size_t r_beg, std::size_t r_end) {
            for (std::size_t r = r_beg; r < r_end; ++r) {
              double cur_n = base_n;
              double cur_sum = row_sums_[r];
              double cur_mu = row_mean_[r];
              double cur_m2 = row_m2_[r];
              uint64_t cur_nnz = row_nnz_[r];
              uint64_t cur_pos = row_pos_nnz_[r];
              for (int t = 0; t < threads; ++t) {
                const std::size_t ut = static_cast<std::size_t>(t);
                const double nb = thr_n[ut];
                if (nb <= 0.0) continue;
                cur_sum += thr_sum[ut][r];
                cur_nnz += thr_nnz[ut][r];
                cur_pos += thr_pos[ut][r];
                if (cur_n == 0.0) {
                  cur_mu = thr_mu[ut][r];
                  cur_m2 = thr_m2[ut][r];
                } else {
                  const double n_new = cur_n + nb;
                  const double delta = thr_mu[ut][r] - cur_mu;
                  const double sb_ratio = nb / n_new;
                  cur_mu += delta * sb_ratio;
                  cur_m2 += thr_m2[ut][r] + delta * delta * (cur_n * sb_ratio);
                }
                cur_n += nb;
              }
              row_sums_[r] = cur_sum;
              row_mean_[r] = cur_mu;
              row_m2_[r] = cur_m2;
              row_nnz_[r] = cur_nnz;
              row_pos_nnz_[r] = cur_pos;
            }
          });
    }

    File pending(std::exchange(data_fp_, nullptr), &std::fclose);
    for (int sb = 0; sb < n_sub; ++sb) {
      const EncodedBlock& eb = enc[static_cast<std::size_t>(sb)];
      BlockMeta bm{};
      bm.col_start = ncol_total_;
      bm.col_count = eb.col_count;
      bm.nnz_block = eb.nnz_block;
      bm.idx_offset = data_offset_;
      bm.idx_nbytes = eb.idx_bytes.size();
      write_exact(pending.get(), eb.idx_bytes.data(), eb.idx_bytes.size(),
                  "writer(idx)");
      data_offset_ += bm.idx_nbytes;

      bm.val_offset = data_offset_;
      bm.val_nbytes = eb.val_bytes.size();
      write_exact(pending.get(), eb.val_bytes.data(), eb.val_bytes.size(),
                  "writer(val)");
      data_offset_ += bm.val_nbytes;
      bm.colnnz_offset = ncol_total_;

      blocks_.push_back(bm);
      col_nnz_.insert(col_nnz_.end(), eb.col_nnz.begin(), eb.col_nnz.end());
      col_pos_nnz_.insert(col_pos_nnz_.end(), eb.col_pos_nnz.begin(),
                          eb.col_pos_nnz.end());
      col_sums_.insert(col_sums_.end(), eb.col_sums.begin(), eb.col_sums.end());
      ncol_total_ += eb.col_count;
      nnz_total_ += eb.nnz_block;
    }
    data_fp_ = pending.release();
  }

  void finalize(const CharacterVector& rownames,
                const CharacterVector& colnames) {
    if (finalized_) return;
    if (!data_fp_)
      throw std::runtime_error("DiskMatrix writer: previous write failed");
    if (rownames.size() > 0 &&
        static_cast<uint64_t>(rownames.size()) != nrow_) {
      throw std::runtime_error(
          "DiskMatrix writer: rownames length does not match nrow");
    }
    if (colnames.size() > 0 &&
        static_cast<uint64_t>(colnames.size()) != ncol_total_) {
      throw std::runtime_error(
          "DiskMatrix writer: colnames length does not match ncol");
    }

    close_output(std::exchange(data_fp_, nullptr));
    if (dtype_ == kDtypeUint32 && ncol_total_) {
#ifdef __SIZEOF_INT128__
      const tm_u128 n_u128 = static_cast<tm_u128>(ncol_total_);
      const double n_d = static_cast<double>(ncol_total_);
      for (std::size_t r = 0; r < nrow_; ++r) {
        const uint64_t s1 = row_u128_[r].sum;
        const tm_u128 s2 = row_u128_[r].sum2;
        row_sums_[r] = static_cast<double>(s1);
        row_mean_[r] = static_cast<double>(s1) / n_d;
        const tm_u128 num =
            n_u128 * s2 - static_cast<tm_u128>(s1) * static_cast<tm_u128>(s1);
        row_m2_[r] = static_cast<double>(num) / n_d;
      }
#else
      for (std::size_t r = 0; r < nrow_; ++r)
        row_mean_[r] = row_sums_[r] / ncol_total_;
#endif
    }

    {
      File output(std::fopen(join_path(dir_, "blocks.idx").c_str(), "wb"),
                  &std::fclose);
      std::FILE* fp = output.get();
      if (!fp)
        throw std::runtime_error("DiskMatrix: failed to create blocks.idx");
      write_exact(fp, blocks_.data(), blocks_.size() * sizeof(BlockMeta),
                  "writer(blocks.idx)");
      close_output(output.release());
    }
    {
      File output(std::fopen(join_path(dir_, "colnnz.bin").c_str(), "wb"),
                  &std::fclose);
      std::FILE* fp = output.get();
      if (!fp)
        throw std::runtime_error("DiskMatrix: failed to create colnnz.bin");
      write_exact(fp, col_nnz_.data(), col_nnz_.size() * sizeof(uint32_t),
                  "writer(colnnz.bin)");
      close_output(output.release());
    }
    {
      File output(std::fopen(join_path(dir_, "stats.bin").c_str(), "wb"),
                  &std::fclose);
      std::FILE* fp = output.get();
      if (!fp)
        throw std::runtime_error("DiskMatrix: failed to create stats.bin");
      write_exact(fp, col_sums_.data(), col_sums_.size() * sizeof(double),
                  "writer(col_sums)");
      write_exact(fp, col_pos_nnz_.data(),
                  col_pos_nnz_.size() * sizeof(uint32_t),
                  "writer(col_pos_nnz)");
      write_exact(fp, row_sums_.data(), row_sums_.size() * sizeof(double),
                  "writer(row_sums)");
      write_exact(fp, row_mean_.data(), row_mean_.size() * sizeof(double),
                  "writer(row_mean)");
      write_exact(fp, row_m2_.data(), row_m2_.size() * sizeof(double),
                  "writer(row_m2)");
      write_exact(fp, row_nnz_.data(), row_nnz_.size() * sizeof(uint64_t),
                  "writer(row_nnz)");
      write_exact(fp, row_pos_nnz_.data(),
                  row_pos_nnz_.size() * sizeof(uint64_t),
                  "writer(row_pos_nnz)");
      close_output(output.release());
    }
    write_lines_file(join_path(dir_, "rownames.txt"), rownames);
    write_lines_file(join_path(dir_, "colnames.txt"), colnames);

    FileHeader hdr{};
    std::memcpy(hdr.magic, kMagicV1, 8);
    hdr.version = kFormatVersion;
    hdr.dtype = dtype_;
    hdr.codec = kCodecDeltaVarint;
    hdr.block_cols = block_cols_;
    hdr.nrow = nrow_;
    hdr.ncol = ncol_total_;
    hdr.nnz = nnz_total_;
    hdr.n_blocks = blocks_.size();
    hdr.has_stats = 1;
    {
      File output(std::fopen(join_path(dir_, "header.bin").c_str(), "wb"),
                  &std::fclose);
      std::FILE* fp = output.get();
      if (!fp)
        throw std::runtime_error("DiskMatrix: failed to create header.bin");
      write_exact(fp, &hdr, sizeof(FileHeader), "writer(header.bin)");
      close_output(output.release());
    }
    invalidate_disk_meta(dir_);
    finalized_ = true;
  }

 private:
  std::string dir_;
  uint64_t nrow_;
  uint32_t dtype_;
  uint32_t block_cols_;
  std::FILE* data_fp_ = nullptr;
  uint64_t data_offset_ = 0;
  uint64_t ncol_total_ = 0;
  uint64_t nnz_total_ = 0;
  bool finalized_ = false;
  std::vector<BlockMeta> blocks_;
  std::vector<uint32_t> col_nnz_;
  std::vector<uint32_t> col_pos_nnz_;
  std::vector<double> col_sums_;
  std::vector<double> row_sums_;
  std::vector<double> row_mean_;
  std::vector<double> row_m2_;
  std::vector<uint64_t> row_nnz_;
  std::vector<uint64_t> row_pos_nnz_;
#ifdef __SIZEOF_INT128__
  std::vector<RowU128> row_u128_;
#endif
};

inline uint64_t lsi_splitmix64(uint64_t x) {
  x += 0x9e3779b97f4a7c15ULL;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
  return x ^ (x >> 31);
}

inline double lsi_sketch_normal(uint64_t seed, int64_t cell_idx, int col_j) {
  const uint64_t h1 = lsi_splitmix64(
      seed ^ (static_cast<uint64_t>(cell_idx) * 0x9e3779b97f4a7c15ULL) ^
      (static_cast<uint64_t>(col_j) * 0xbf58476d1ce4e5b9ULL));
  const uint64_t h2 = lsi_splitmix64(h1 ^ 0x94d049bb133111ebULL);
  const double u1 =
      (static_cast<double>(h1 >> 11) + 0.5) * (1.0 / 9007199254740992.0);
  const double u2 =
      (static_cast<double>(h2 >> 11) + 0.5) * (1.0 / 9007199254740992.0);
  return std::sqrt(-2.0 * std::log(u1)) * std::cos(2.0 * M_PI * u2);
}



inline void find_row_band_u32(const uint32_t* row_idx, uint32_t col_start,
                              uint32_t col_end, uint32_t r_lo, uint32_t r_hi,
                              uint32_t& k_beg, uint32_t& k_end) {
  const uint32_t* beg_ptr =
      std::lower_bound(row_idx + col_start, row_idx + col_end, r_lo);
  const uint32_t* end_ptr = std::lower_bound(beg_ptr, row_idx + col_end, r_hi);
  k_beg = static_cast<uint32_t>(beg_ptr - row_idx);
  k_end = static_cast<uint32_t>(end_ptr - row_idx);
}

}

// [[Rcpp::export]]
SEXP disk_writer_open_impl(std::string path, double nrow,
                           std::string dtype = "uint32", int block_cols = 128) {
  if (!std::isfinite(nrow) || nrow < 0.0 || nrow > INT_MAX ||
      std::floor(nrow) != nrow) {
    throw std::runtime_error("disk_writer_open_impl: invalid nrow");
  }
  const uint32_t dt = thismatrix_disk::parse_dtype(dtype);
  const uint32_t bc = block_cols > 0 ? static_cast<uint32_t>(block_cols) : 128U;
  auto* w = new thismatrix_disk::DiskMatrixWriter(
      path, static_cast<uint64_t>(nrow), dt, bc);
  return Rcpp::XPtr<thismatrix_disk::DiskMatrixWriter>(w, true);
}

// [[Rcpp::export]]
void disk_writer_append_csc_impl(SEXP writer_xptr, IntegerVector p,
                                 IntegerVector i, NumericVector x,
                                 int ncol_chunk, int n_threads = 0) {
  Rcpp::XPtr<thismatrix_disk::DiskMatrixWriter> w(writer_xptr);
  thismatrix_disk::validate_csc(p, i, x, static_cast<int>(w->nrow()),
                                ncol_chunk);
  w->append_csc(INTEGER(p), INTEGER(i), REAL(x), ncol_chunk, n_threads);
}

// [[Rcpp::export]]
void disk_writer_finalize_impl(SEXP writer_xptr, CharacterVector rownames,
                               CharacterVector colnames) {
  Rcpp::XPtr<thismatrix_disk::DiskMatrixWriter> w(writer_xptr);
  w->finalize(rownames, colnames);
}

// [[Rcpp::export]]
void disk_write_dgc_impl(std::string path, IntegerVector p, IntegerVector i,
                         NumericVector x, int nrow, int ncol, std::string dtype,
                         int block_cols, CharacterVector rownames,
                         CharacterVector colnames, int n_threads = 0) {
  thismatrix_disk::validate_csc(p, i, x, nrow, ncol);
  if (nrow < 0) {
    throw std::runtime_error("disk_write_dgc_impl: invalid CSC dimensions");
  }
  const uint32_t dt = thismatrix_disk::parse_dtype(dtype);
  const uint32_t bc = block_cols > 0 ? static_cast<uint32_t>(block_cols) : 128U;
  thismatrix_disk::DiskMatrixWriter writer(path, static_cast<uint64_t>(nrow),
                                           dt, bc);
  if (ncol > 0) {
    writer.append_csc(INTEGER(p), INTEGER(i), REAL(x), ncol, n_threads);
  }
  writer.finalize(rownames, colnames);
}

// [[Rcpp::export]]
List disk_info_impl(std::string path, bool blocks_only = false,
                    Nullable<IntegerVector> columns = R_NilValue) {
  auto meta_ptr = thismatrix_disk::get_disk_meta(path);
  const thismatrix_disk::DiskMeta& meta = *meta_ptr;
  if (columns.isNotNull()) {
    const IntegerVector selected(columns.get());
    const R_xlen_t n = selected.size() ? selected.size() : meta.col_nnz.size();
    IntegerVector sizes(n);
    for (R_xlen_t j = 0; j < n; ++j) {
      const R_xlen_t col = selected.size() ? static_cast<R_xlen_t>(selected[j]) : j + 1;
      if (col < 1 || static_cast<std::size_t>(col) > meta.col_nnz.size())
        stop("DiskMatrix: column index out of bounds");
      sizes[j] = static_cast<int>(meta.col_nnz[col - 1]);
    }
    return List::create(Named("column_sizes") = sizes);
  }
  IntegerVector ends(meta.blocks.size());
  for (std::size_t i = 0; i < meta.blocks.size(); ++i) {
    ends[i] = meta.blocks[i].col_start + meta.blocks[i].col_count;
  }
  if (blocks_only) {
    return List::create(Named("block_ends") = ends);
  }
  CharacterVector rn = thismatrix_disk::read_lines_file(
      thismatrix_disk::join_path(path, "rownames.txt"));
  CharacterVector cn = thismatrix_disk::read_lines_file(
      thismatrix_disk::join_path(path, "colnames.txt"));
  return List::create(
      Named("block_ends") = ends,
      Named("nrow") = static_cast<int>(meta.hdr.nrow),
      Named("ncol") = static_cast<int>(meta.hdr.ncol),
      Named("nnz") = static_cast<double>(meta.hdr.nnz),
      Named("dtype") = thismatrix_disk::dtype_to_string(meta.hdr.dtype),
      Named("block_cols") = static_cast<int>(meta.hdr.block_cols),
      Named("n_blocks") = static_cast<int>(meta.hdr.n_blocks),
      Named("has_stats") = (meta.hdr.has_stats != 0), Named("rownames") = rn,
      Named("colnames") = cn);
}

// [[Rcpp::export]]
List disk_cached_stats_impl(std::string path) {
  auto meta_ptr = thismatrix_disk::get_disk_meta(path);
  const thismatrix_disk::DiskMeta& meta = *meta_ptr;
  thismatrix_disk::CachedStats st = thismatrix_disk::load_cached_stats(meta);
  NumericVector row_nnz(st.row_nnz.size());
  NumericVector row_pos_nnz(st.row_pos_nnz.size());
  IntegerVector col_pos_nnz(st.col_pos_nnz.size());
  for (std::size_t k = 0; k < st.row_nnz.size(); ++k) {
    row_nnz[k] = static_cast<double>(st.row_nnz[k]);
    row_pos_nnz[k] = static_cast<double>(st.row_pos_nnz[k]);
  }
  for (std::size_t k = 0; k < st.col_pos_nnz.size(); ++k) {
    col_pos_nnz[k] = static_cast<int>(st.col_pos_nnz[k]);
  }
  return List::create(
      Named("col_sums") = NumericVector(st.col_sums.begin(), st.col_sums.end()),
      Named("col_pos_nnz") = col_pos_nnz,
      Named("row_sums") = NumericVector(st.row_sums.begin(), st.row_sums.end()),
      Named("row_mean") = NumericVector(st.row_mean.begin(), st.row_mean.end()),
      Named("row_m2") = NumericVector(st.row_m2.begin(), st.row_m2.end()),
      Named("row_nnz") = row_nnz, Named("row_pos_nnz") = row_pos_nnz);
}

// [[Rcpp::export]]
List disk_stats_impl(std::string path, IntegerVector row_idx,
                     IntegerVector col_idx, int transform_code,
                     NumericVector col_scale, bool use_cached_stats = true,
                     int n_threads = 0, bool rows_only = false) {
  auto meta_ptr = thismatrix_disk::get_disk_meta(path);
  const thismatrix_disk::DiskMeta& meta = *meta_ptr;
  const bool full_view = (row_idx.size() == 0 && col_idx.size() == 0);
  if (use_cached_stats && full_view &&
      transform_code == thismatrix_disk::kTransformNone && meta.hdr.has_stats) {
    return disk_cached_stats_impl(path);
  }

  thismatrix_disk::RowProjection rp =
      thismatrix_disk::build_row_projection(meta.hdr.nrow, row_idx);
  int view_ncol = 0;
  auto plan = thismatrix_disk::build_block_col_plan(meta, col_idx, view_ncol);
  if (transform_code != thismatrix_disk::kTransformNone &&
      col_scale.size() != view_ncol) {
    throw std::runtime_error("disk_stats_impl: col_scale length mismatch");
  }

  NumericVector col_sums(view_ncol, 0.0);
  IntegerVector col_pos_nnz(view_ncol, 0);
  NumericVector row_sums(rp.view_nrow, 0.0);
  NumericVector row_pos_nnz(rp.view_nrow, 0.0);
  if (plan.empty() || rp.view_nrow == 0) {
    return List::create(
        Named("col_sums") = col_sums, Named("col_pos_nnz") = col_pos_nnz,
        Named("row_sums") = row_sums, Named("row_pos_nnz") = row_pos_nnz);
  }

  const int threads =
      omp_thread_count(n_threads, static_cast<int>(plan.size()));
  thismatrix_disk::ParallelFileReader reader(
      thismatrix_disk::join_path(path, "data.bin"), threads);
  const thismatrix_disk::EntryTransform entry_value(transform_code, col_scale, meta.hdr.nrow);
  const double* cscale_p = col_scale.size() > 0 ? REAL(col_scale) : nullptr;
  double* csum_out = REAL(col_sums);
  int* cpos_out = INTEGER(col_pos_nnz);
  double* rsum_p = REAL(row_sums);
  double* rpos_p = REAL(row_pos_nnz);

  if (transform_code == thismatrix_disk::kTransformNone &&
      meta.hdr.dtype == thismatrix_disk::kDtypeUint32) {
    std::vector<std::vector<uint64_t>> thr_rsum(
        static_cast<std::size_t>(threads),
        std::vector<uint64_t>(rp.view_nrow, 0));
    std::vector<std::vector<uint64_t>> thr_rpos(
        static_cast<std::size_t>(threads),
        std::vector<uint64_t>(rp.view_nrow, 0));
    std::vector<std::vector<uint8_t>> raw_idx_buf(
        static_cast<std::size_t>(threads));
    std::vector<std::vector<uint8_t>> raw_val_buf(
        static_cast<std::size_t>(threads));
    std::vector<thismatrix_disk::DecodedBlockCompact> blk_buf(
        static_cast<std::size_t>(threads));

    thismatrix_parallel::parallel_for_dynamic(
        plan.size(), threads, [&](int tid, std::size_t pi) {
          const auto& sel = plan[pi];
          const std::size_t ut = static_cast<std::size_t>(tid);
          auto& blk = blk_buf[ut];
          thismatrix_disk::decode_block_compact(
              meta, reader, sel.block_id, raw_idx_buf[ut], raw_val_buf[ut], blk,
              tid, sel.max_col, thismatrix_disk::compact_filter(rp));
          uint64_t* rsum_loc = thr_rsum[ut].data();
          uint64_t* rpos_loc = thr_rpos[ut].data();
          const uint32_t* r_arr = blk.row_idx.data();
          const uint32_t* v_arr = blk.val_u32.data();
          for (const auto& pair_c : sel.cols) {
            const uint32_t lc = pair_c.first;
            const int out_c = pair_c.second;
            uint64_t csum = 0;
            int cpos = 0;
            const uint32_t k0 = blk.col_ptr[lc];
            const uint32_t k1 = blk.col_ptr[lc + 1];
            if (rp.identity) {
              for (uint32_t k = k0; k < k1; ++k) {
                const uint32_t v = v_arr[k];
                if (v == 0U) continue;
                const uint32_t br = r_arr[k];
                csum += v;
                rsum_loc[br] += v;
                ++cpos;
                ++rpos_loc[br];
              }
            } else if (!rp.has_duplicates) {
              for (uint32_t k = k0; k < k1; ++k) {
                const int vr = rp.single_map[r_arr[k]];
                if (vr < 0) continue;
                const uint32_t v = v_arr[k];
                if (v == 0U) continue;
                csum += v;
                rsum_loc[vr] += v;
                ++cpos;
                ++rpos_loc[vr];
              }
            } else {
              for (uint32_t k = k0; k < k1; ++k) {
                const uint32_t v = v_arr[k];
                if (v == 0U) continue;
                for (int vr : rp.multi_map[r_arr[k]]) {
                  csum += v;
                  rsum_loc[vr] += v;
                  ++cpos;
                  ++rpos_loc[vr];
                }
              }
            }
            csum_out[out_c] = static_cast<double>(csum);
            cpos_out[out_c] = cpos;
          }
        });

    thismatrix_parallel::parallel_for_static(
        static_cast<std::size_t>(rp.view_nrow), threads,
        [&](int, std::size_t r_beg, std::size_t r_end) {
          for (std::size_t r = r_beg; r < r_end; ++r) {
            uint64_t rs = 0, rp_cnt = 0;
            for (int t = 0; t < threads; ++t) {
              rs += thr_rsum[static_cast<std::size_t>(t)][r];
              rp_cnt += thr_rpos[static_cast<std::size_t>(t)][r];
            }
            rsum_p[r] = static_cast<double>(rs);
            rpos_p[r] = static_cast<double>(rp_cnt);
          }
        });
    return List::create(
        Named("col_sums") = col_sums, Named("col_pos_nnz") = col_pos_nnz,
        Named("row_sums") = row_sums, Named("row_pos_nnz") = row_pos_nnz);
  }

  const auto super_blocks = thismatrix_disk::build_super_blocks(plan, 4096);
  const std::size_t n_sb = super_blocks.size();
  const int sb_threads = omp_thread_count(n_threads, static_cast<int>(n_sb));
  const std::size_t nr = static_cast<std::size_t>(rp.view_nrow);
  const std::size_t per_blk =
      std::max<std::size_t>(1, nr * (sizeof(double) + sizeof(uint64_t)));
  const std::size_t batch_k = std::max<std::size_t>(
      1, std::min<std::size_t>(
             n_sb,
             std::min<std::size_t>(
                 32, std::max<std::size_t>(static_cast<std::size_t>(sb_threads),
                                           (32ULL << 20) / per_blk))));
  std::vector<std::vector<double>> blk_rsum(batch_k,
                                            std::vector<double>(nr, 0.0));
  std::vector<std::vector<uint64_t>> blk_rpos(batch_k,
                                              std::vector<uint64_t>(nr, 0));
  std::vector<std::vector<uint8_t>> raw_idx_buf(
      static_cast<std::size_t>(sb_threads));
  std::vector<std::vector<uint8_t>> raw_val_buf(
      static_cast<std::size_t>(sb_threads));
  std::vector<thismatrix_disk::DecodedBlockCompact> blk_buf(
      static_cast<std::size_t>(sb_threads));

  for (std::size_t s0 = 0; s0 < n_sb; s0 += batch_k) {
    Rcpp::checkUserInterrupt();
    const std::size_t cnt = std::min(batch_k, n_sb - s0);
    thismatrix_parallel::parallel_for_dynamic(
        cnt, sb_threads, [&](int tid, std::size_t bi) {
          const auto range = super_blocks[s0 + bi];
          const std::size_t ut = static_cast<std::size_t>(tid);
          auto& blk = blk_buf[ut];
          auto& rsum_loc = blk_rsum[bi];
          auto& rpos_loc = blk_rpos[bi];
          std::fill(rsum_loc.begin(), rsum_loc.end(), 0.0);
          std::fill(rpos_loc.begin(), rpos_loc.end(), 0);
          for (std::size_t pi = range.first; pi < range.second; ++pi) {
            const auto& sel = plan[pi];
            thismatrix_disk::decode_block_compact(
                meta, reader, sel.block_id, raw_idx_buf[ut], raw_val_buf[ut],
                blk, tid, sel.max_col, thismatrix_disk::compact_filter(rp));
            for (const auto& pair_c : sel.cols) {
              const uint32_t lc = pair_c.first;
              const int out_c = pair_c.second;
              const double cs = cscale_p ? cscale_p[out_c] : 1.0;
              double csum = 0.0;
              int cpos = 0;
              const uint32_t k0 = blk.col_ptr[lc];
              const uint32_t k1 = blk.col_ptr[lc + 1];
              if (rp.identity && blk.dtype == thismatrix_disk::kDtypeUint32 &&
                  transform_code == thismatrix_disk::kTransformLog1pNorm &&
                  k1 - k0 >= 64U) {
                const thismatrix_disk::CountLogTable table(cs, false);
                if (rows_only) {
                  for (uint32_t k = k0; k < k1; ++k) {
                    const uint32_t count = blk.val_u32[k];
                    rsum_loc[blk.row_idx[k]] += count < table.size
                        ? table.logs[count]
                        : thismatrix_disk::apply_transform(count, transform_code, cs);
                  }
                  continue;
                }
                for (uint32_t k = k0; k < k1; ++k) {
                  const uint32_t count = blk.val_u32[k];
                  const double v = count < table.size
                      ? table.logs[count]
                      : thismatrix_disk::apply_transform(count, transform_code, cs);
                  if (v == 0.0) continue;
                  const uint32_t br = blk.row_idx[k];
                  csum += v;
                  rsum_loc[br] += v;
                  if (v > 0.0) {
                    ++cpos;
                    ++rpos_loc[br];
                  }
                }
              } else if (rp.identity) {
                for (uint32_t k = k0; k < k1; ++k) {
                  const double v = entry_value(blk.val_at(k), cs, blk.row_idx[k]);
                  if (v == 0.0) continue;
                  const uint32_t br = blk.row_idx[k];
                  csum += v;
                  rsum_loc[br] += v;
                  if (v > 0.0) {
                    ++cpos;
                    ++rpos_loc[br];
                  }
                }
              } else if (!rp.has_duplicates) {
                for (uint32_t k = k0; k < k1; ++k) {
                  const int vr = rp.single_map[blk.row_idx[k]];
                  if (vr < 0) continue;
                  const double v = entry_value(blk.val_at(k), cs, blk.row_idx[k]);
                  if (v == 0.0) continue;
                  csum += v;
                  rsum_loc[vr] += v;
                  if (v > 0.0) {
                    ++cpos;
                    ++rpos_loc[vr];
                  }
                }
              } else {
                for (uint32_t k = k0; k < k1; ++k) {
                  const auto& vlist = rp.multi_map[blk.row_idx[k]];
                  if (vlist.empty()) continue;
                  const double v = entry_value(blk.val_at(k), cs, blk.row_idx[k]);
                  if (v == 0.0) continue;
                  for (int vr : vlist) {
                    csum += v;
                    rsum_loc[vr] += v;
                    if (v > 0.0) {
                      ++cpos;
                      ++rpos_loc[vr];
                    }
                  }
                }
              }
              csum_out[out_c] = csum;
              cpos_out[out_c] = cpos;
            }
          }
        });

    thismatrix_parallel::parallel_for_static(
        nr, sb_threads, [&](int, std::size_t r_beg, std::size_t r_end) {
          for (std::size_t r = r_beg; r < r_end; ++r) {
            double acc = rsum_p[r];
            double pos_acc = rpos_p[r];
            for (std::size_t bi = 0; bi < cnt; ++bi) {
              acc += blk_rsum[bi][r];
              pos_acc += static_cast<double>(blk_rpos[bi][r]);
            }
            rsum_p[r] = acc;
            rpos_p[r] = pos_acc;
          }
        });
  }
  return List::create(
      Named("col_sums") = col_sums, Named("col_pos_nnz") = col_pos_nnz,
      Named("row_sums") = row_sums, Named("row_pos_nnz") = row_pos_nnz);
}

// [[Rcpp::export]]
List disk_slice_dgc_impl(std::string path, IntegerVector row_idx,
                         IntegerVector col_idx, int transform_code,
                         NumericVector col_scale, int n_threads = 0) {
  auto meta_ptr = thismatrix_disk::get_disk_meta(path);
  const thismatrix_disk::DiskMeta& meta = *meta_ptr;
  bool direct = !row_idx.size();
  if (direct) {
    uint64_t total = col_idx.size() ? 0 : meta.hdr.nnz;
    for (int col : col_idx) {
      if (col > 0 && static_cast<uint64_t>(col) <= meta.hdr.ncol)
        total += meta.col_nnz[col - 1];
    }
    direct = total <= INT_MAX;
    if (!direct && !transform_code)
      throw std::runtime_error(
          "DiskMatrix: slice exceeds 32-bit dgCMatrix limit");
  }
  thismatrix_disk::RowProjection rp =
      thismatrix_disk::build_row_projection(meta.hdr.nrow, row_idx);
  int view_ncol = 0;
  auto plan = thismatrix_disk::build_block_col_plan(meta, col_idx, view_ncol);
  if (transform_code != thismatrix_disk::kTransformNone &&
      col_scale.size() != view_ncol) {
    throw std::runtime_error("disk_slice_dgc_impl: col_scale length mismatch");
  }

  if (view_ncol == 0 || rp.view_nrow == 0 || plan.empty()) {
    return List::create(
        Named("p") = IntegerVector(static_cast<R_xlen_t>(view_ncol) + 1, 0),
        Named("i") = IntegerVector(0), Named("x") = NumericVector(0),
        Named("nrow") = rp.view_nrow, Named("ncol") = view_ncol);
  }

  const int threads =
      omp_thread_count(n_threads, static_cast<int>(plan.size()));
  thismatrix_disk::ParallelFileReader reader(
      thismatrix_disk::join_path(path, "data.bin"), threads);
  const thismatrix_disk::EntryTransform entry_value(transform_code, col_scale, meta.hdr.nrow);
  const double* cscale_p = col_scale.size() > 0 ? REAL(col_scale) : nullptr;

  const bool project_block = !rp.identity && rp.strictly_increasing &&
      plan.size() == 1 && static_cast<uint64_t>(rp.view_nrow) >= meta.hdr.nrow / 2 &&
      static_cast<uint64_t>(view_ncol) == meta.blocks[plan[0].block_id].col_count &&
      meta.blocks[plan[0].block_id].nnz_block <= 32000000 &&
      plan[0].cols.size() == static_cast<std::size_t>(view_ncol) &&
      std::all_of(plan[0].cols.begin(), plan[0].cols.end(),
                  [](const auto& col) { return static_cast<int>(col.first) == col.second; });
  if ((rp.identity && direct) ||
      ((rp.identity || project_block) && transform_code == thismatrix_disk::kTransformNone)) {
    IntegerVector p_out(static_cast<R_xlen_t>(view_ncol) + 1);
    int* pp = INTEGER(p_out);
    uint64_t total_nnz = 0;
    pp[0] = 0;
    if (col_idx.size() == 0) {
      for (int c = 0; c < view_ncol; ++c) {
        total_nnz += meta.col_nnz[static_cast<std::size_t>(c)];
        if (total_nnz > static_cast<uint64_t>(INT_MAX)) {
          throw std::runtime_error(
              "DiskMatrix: slice exceeds 32-bit dgCMatrix limit");
        }
        pp[c + 1] = static_cast<int>(total_nnz);
      }
    } else {
      for (int c = 0; c < view_ncol; ++c) {
        total_nnz += meta.col_nnz[static_cast<std::size_t>(col_idx[c] - 1)];
        if (total_nnz > static_cast<uint64_t>(INT_MAX)) {
          throw std::runtime_error(
              "DiskMatrix: slice exceeds 32-bit dgCMatrix limit");
        }
        pp[c + 1] = static_cast<int>(total_nnz);
      }
    }

    IntegerVector i_out(static_cast<R_xlen_t>(total_nnz));
    NumericVector x_out(static_cast<R_xlen_t>(total_nnz));
    int* ip = INTEGER(i_out);
    double* xp = REAL(x_out);
    std::vector<std::vector<uint8_t>> raw_idx_buf(
        static_cast<std::size_t>(threads));
    std::vector<std::vector<uint8_t>> raw_val_buf(
        static_cast<std::size_t>(threads));
    std::vector<thismatrix_disk::DecodedBlockCompact> blk_buf(
        static_cast<std::size_t>(threads));

    std::vector<unsigned char> dropped(threads);
    thismatrix_parallel::parallel_for_dynamic(
        plan.size(), threads, [&](int tid, std::size_t pi) {
          const auto& sel = plan[pi];
          const std::size_t ut = static_cast<std::size_t>(tid);
          const thismatrix_disk::BlockMeta& bm = meta.blocks[sel.block_id];
          bool is_full_contig =
              (sel.cols.size() == bm.col_count && bm.col_count > 0);
          const int base_out = is_full_contig ? sel.cols[0].second : 0;
          if (is_full_contig) {
            for (uint32_t c = 0; c < bm.col_count; ++c) {
              if (sel.cols[c].first != c ||
                  sel.cols[c].second != base_out + static_cast<int>(c)) {
                is_full_contig = false;
                break;
              }
            }
          }
          if (is_full_contig) {
            thismatrix_disk::decode_block_direct_dgc(
                meta, reader, sel.block_id, raw_idx_buf[ut], raw_val_buf[ut],
                ip + pp[base_out], xp + pp[base_out], tid);
          } else {
            auto& blk = blk_buf[ut];
            thismatrix_disk::decode_block_compact(
                meta, reader, sel.block_id, raw_idx_buf[ut], raw_val_buf[ut],
                blk, tid, sel.max_col);
            for (const auto& pair_c : sel.cols) {
              const uint32_t lc = pair_c.first;
              const int out_c = pair_c.second;
              const uint32_t k0 = blk.col_ptr[lc];
              const uint32_t k1 = blk.col_ptr[lc + 1];
              const uint32_t cnt = k1 - k0;
              if (cnt == 0) continue;
              int* dr = ip + pp[out_c];
              double* dv = xp + pp[out_c];
              const uint32_t* sr = blk.row_idx.data() + k0;
              for (uint32_t q = 0; q < cnt; ++q)
                dr[q] = static_cast<int>(sr[q]);
              if (blk.dtype == thismatrix_disk::kDtypeUint32) {
                const uint32_t* sv = blk.val_u32.data() + k0;
                for (uint32_t q = 0; q < cnt; ++q)
                  dv[q] = static_cast<double>(sv[q]);
              } else if (blk.dtype == thismatrix_disk::kDtypeFloat32) {
                const float* sv = blk.val_f32.data() + k0;
                for (uint32_t q = 0; q < cnt; ++q)
                  dv[q] = static_cast<double>(sv[q]);
              } else {
                std::memcpy(dv, blk.val_f64.data() + k0,
                            static_cast<std::size_t>(cnt) * sizeof(double));
              }
            }
          }
          if (transform_code != thismatrix_disk::kTransformNone) {
            for (const auto& selected : sel.cols) {
              const int c = selected.second;
              const double scale = cscale_p[c];
              for (int k = pp[c]; k < pp[c + 1]; ++k) {
                xp[k] = entry_value(xp[k], scale, ip[k]);
                if (xp[k] == 0.0) dropped[ut] = 1;
              }
            }
          }
        });

    if (project_block || std::any_of(dropped.begin(), dropped.end(),
                                     [](unsigned char flag) { return flag != 0; })) {
      int write = 0;
      int read = 0;
      for (int c = 0; c < view_ncol; ++c) {
        const int end = pp[c + 1];
        for (; read < end; ++read) {
          const int row = project_block ? rp.single_map[ip[read]] : ip[read];
          if (row < 0 || (!project_block && xp[read] == 0.0)) continue;
          ip[write] = row;
          xp[write++] = xp[read];
        }
        pp[c + 1] = write;
      }
      if (write < i_out.size()) {
        i_out = IntegerVector(ip, ip + write);
        x_out = NumericVector(xp, xp + write);
      }
    }
    return List::create(Named("p") = p_out, Named("i") = i_out,
                        Named("x") = x_out, Named("nrow") = rp.view_nrow,
                        Named("ncol") = view_ncol);
  }

  std::vector<std::vector<int>> col_rows(static_cast<std::size_t>(view_ncol));
  std::vector<std::vector<double>> col_vals(
      static_cast<std::size_t>(view_ncol));
  std::vector<std::vector<uint8_t>> raw_idx_buf(
      static_cast<std::size_t>(threads));
  std::vector<std::vector<uint8_t>> raw_val_buf(
      static_cast<std::size_t>(threads));
  std::vector<thismatrix_disk::DecodedBlockCompact> blk_buf(
      static_cast<std::size_t>(threads));
  std::vector<std::vector<std::pair<int, double>>> tmp_pairs_buf(
      static_cast<std::size_t>(threads));

  thismatrix_parallel::parallel_for_dynamic(
      plan.size(), threads, [&](int tid, std::size_t pi) {
        const auto& sel = plan[pi];
        const std::size_t ut = static_cast<std::size_t>(tid);
        auto& blk = blk_buf[ut];
        auto& tmp_pairs = tmp_pairs_buf[ut];
        thismatrix_disk::decode_block_compact(
            meta, reader, sel.block_id, raw_idx_buf[ut], raw_val_buf[ut], blk,
            tid, sel.max_col, thismatrix_disk::compact_filter(rp));
        for (const auto& pair_c : sel.cols) {
          const uint32_t lc = pair_c.first;
          const int out_c = pair_c.second;
          const double cs = cscale_p ? cscale_p[out_c] : 1.0;
          const uint32_t k0 = blk.col_ptr[lc];
          const uint32_t k1 = blk.col_ptr[lc + 1];

          if (rp.identity) {
            auto& cr = col_rows[static_cast<std::size_t>(out_c)];
            auto& cv = col_vals[static_cast<std::size_t>(out_c)];
            cr.reserve(k1 - k0);
            cv.reserve(k1 - k0);
            for (uint32_t k = k0; k < k1; ++k) {
              const double v = entry_value(blk.val_at(k), cs, blk.row_idx[k]);
              if (transform_code != thismatrix_disk::kTransformNone && v == 0.0)
                continue;
              cr.push_back(static_cast<int>(blk.row_idx[k]));
              cv.push_back(v);
            }
          } else if (rp.strictly_increasing) {
            auto& cr = col_rows[static_cast<std::size_t>(out_c)];
            auto& cv = col_vals[static_cast<std::size_t>(out_c)];
            for (uint32_t k = k0; k < k1; ++k) {
              const int vr = rp.single_map[blk.row_idx[k]];
              if (vr < 0) continue;
              const double v = entry_value(blk.val_at(k), cs, blk.row_idx[k]);
              if (transform_code != thismatrix_disk::kTransformNone && v == 0.0)
                continue;
              cr.push_back(vr);
              cv.push_back(v);
            }
          } else {
            tmp_pairs.clear();
            for (uint32_t k = k0; k < k1; ++k) {
              const uint32_t br = blk.row_idx[k];
              if (!rp.has_duplicates) {
                const int vr = rp.single_map[br];
                if (vr < 0) continue;
                const double v = entry_value(blk.val_at(k), cs, blk.row_idx[k]);
                if (transform_code != thismatrix_disk::kTransformNone &&
                    v == 0.0)
                  continue;
                tmp_pairs.emplace_back(vr, v);
              } else {
                const auto& vlist = rp.multi_map[br];
                if (vlist.empty()) continue;
                const double v = entry_value(blk.val_at(k), cs, blk.row_idx[k]);
                if (transform_code != thismatrix_disk::kTransformNone &&
                    v == 0.0)
                  continue;
                for (int vr : vlist) {
                  tmp_pairs.emplace_back(vr, v);
                }
              }
            }
            std::sort(tmp_pairs.begin(), tmp_pairs.end(),
                      [](const std::pair<int, double>& a,
                         const std::pair<int, double>& b) {
                        return a.first < b.first;
                      });
            auto& cr = col_rows[static_cast<std::size_t>(out_c)];
            auto& cv = col_vals[static_cast<std::size_t>(out_c)];
            cr.resize(tmp_pairs.size());
            cv.resize(tmp_pairs.size());
            for (std::size_t q = 0; q < tmp_pairs.size(); ++q) {
              cr[q] = tmp_pairs[q].first;
              cv[q] = tmp_pairs[q].second;
            }
          }
        }
      });

  uint64_t total_nnz = 0;
  for (int c = 0; c < view_ncol; ++c)
    total_nnz += col_rows[static_cast<std::size_t>(c)].size();
  if (total_nnz > static_cast<uint64_t>(std::numeric_limits<int>::max())) {
    throw std::runtime_error(
        "DiskMatrix: materialized slice exceeds 32-bit dgCMatrix limit (> "
        "2^31-1 non-zeros); subset smaller or use streaming functions");
  }

  IntegerVector p_out(static_cast<R_xlen_t>(view_ncol) + 1);
  IntegerVector i_out(static_cast<R_xlen_t>(total_nnz));
  NumericVector x_out(static_cast<R_xlen_t>(total_nnz));
  int* pp = INTEGER(p_out);
  int* ip = INTEGER(i_out);
  double* xp = REAL(x_out);
  int pos = 0;
  pp[0] = 0;
  for (int c = 0; c < view_ncol; ++c) {
    const std::size_t cnt = col_rows[static_cast<std::size_t>(c)].size();
    if (cnt > 0) {
      std::memcpy(ip + pos, col_rows[static_cast<std::size_t>(c)].data(),
                  cnt * sizeof(int));
      std::memcpy(xp + pos, col_vals[static_cast<std::size_t>(c)].data(),
                  cnt * sizeof(double));
      pos += static_cast<int>(cnt);
    }
    pp[c + 1] = pos;
  }

  return List::create(Named("p") = p_out, Named("i") = i_out,
                      Named("x") = x_out, Named("nrow") = rp.view_nrow,
                      Named("ncol") = view_ncol);
}

// [[Rcpp::export]]
List disk_vst_pass1_impl(std::string path, IntegerVector row_idx,
                         IntegerVector col_idx, int transform_code,
                         NumericVector col_scale, bool use_cached_stats = true,
                         int n_threads = 0) {
  auto meta_ptr = thismatrix_disk::get_disk_meta(path);
  const thismatrix_disk::DiskMeta& meta = *meta_ptr;
  const bool full_view = (row_idx.size() == 0 && col_idx.size() == 0);
  if (use_cached_stats && full_view &&
      transform_code == thismatrix_disk::kTransformNone && meta.hdr.has_stats) {
    thismatrix_disk::CachedStats st = thismatrix_disk::load_cached_stats(meta);
    NumericVector nnz_v(st.row_nnz.size());
    for (std::size_t r = 0; r < st.row_nnz.size(); ++r)
      nnz_v[r] = static_cast<double>(st.row_nnz[r]);
    return List::create(
        Named("mean") = NumericVector(st.row_mean.begin(), st.row_mean.end()),
        Named("m2") = NumericVector(st.row_m2.begin(), st.row_m2.end()),
        Named("nnz") = nnz_v);
  }

  thismatrix_disk::RowProjection rp =
      thismatrix_disk::build_row_projection(meta.hdr.nrow, row_idx);
  int view_ncol = 0;
  auto plan = thismatrix_disk::build_block_col_plan(meta, col_idx, view_ncol);
  if (transform_code && col_scale.size() != view_ncol)
    throw std::runtime_error("DiskMatrix: invalid column scales");
  const int nr = rp.view_nrow;
  NumericVector out_mu(nr, 0.0);
  NumericVector out_m2(nr, 0.0);
  NumericVector out_nnz(nr, 0.0);
  if (plan.empty() || nr == 0) {
    return List::create(Named("mean") = out_mu, Named("m2") = out_m2,
                        Named("nnz") = out_nnz);
  }

#ifdef __SIZEOF_INT128__
  if (transform_code == thismatrix_disk::kTransformNone &&
      meta.hdr.dtype == thismatrix_disk::kDtypeUint32) {
    const int threads =
        omp_thread_count(n_threads, static_cast<int>(plan.size()));
    const std::size_t nr_sz = static_cast<std::size_t>(nr);
    thismatrix_disk::ParallelFileReader reader(
        thismatrix_disk::join_path(path, "data.bin"), threads);
    std::vector<std::vector<thismatrix_disk::RowU128>> thr_acc(
        static_cast<std::size_t>(threads),
        std::vector<thismatrix_disk::RowU128>(nr_sz));
    std::vector<std::vector<uint8_t>> raw_idx_buf(
        static_cast<std::size_t>(threads));
    std::vector<std::vector<uint8_t>> raw_val_buf(
        static_cast<std::size_t>(threads));
    std::vector<thismatrix_disk::DecodedBlockCompact> blk_buf(
        static_cast<std::size_t>(threads));

    thismatrix_parallel::parallel_for_dynamic(
        plan.size(), threads, [&](int tid, std::size_t pi) {
          const auto& sel = plan[pi];
          const std::size_t ut = static_cast<std::size_t>(tid);
          auto& blk = blk_buf[ut];
          thismatrix_disk::decode_block_compact(
              meta, reader, sel.block_id, raw_idx_buf[ut], raw_val_buf[ut], blk,
              tid, sel.max_col);
          thismatrix_disk::RowU128* acc = thr_acc[ut].data();
          const uint32_t* r_arr = blk.row_idx.data();
          const uint32_t* v_arr = blk.val_u32.data();
          for (const auto& pair_c : sel.cols) {
            const uint32_t lc = pair_c.first;
            const uint32_t k0 = blk.col_ptr[lc];
            const uint32_t k1 = blk.col_ptr[lc + 1];
            if (rp.identity) {
              for (uint32_t k = k0; k < k1; ++k) {
                const uint32_t br = r_arr[k];
                const uint32_t uv = v_arr[k];
                auto& st = acc[br];
                st.sum += uv;
                st.sum2 += static_cast<thismatrix_disk::tm_u128>(uv) *
                           static_cast<thismatrix_disk::tm_u128>(uv);
                ++st.nnz;
              }
            } else if (!rp.has_duplicates) {
              for (uint32_t k = k0; k < k1; ++k) {
                const int vr = rp.single_map[r_arr[k]];
                if (vr < 0) continue;
                const uint32_t uv = v_arr[k];
                auto& st = acc[static_cast<std::size_t>(vr)];
                st.sum += uv;
                st.sum2 += static_cast<thismatrix_disk::tm_u128>(uv) *
                           static_cast<thismatrix_disk::tm_u128>(uv);
                ++st.nnz;
              }
            } else {
              for (uint32_t k = k0; k < k1; ++k) {
                const auto& vlist = rp.multi_map[r_arr[k]];
                if (vlist.empty()) continue;
                const uint32_t uv = v_arr[k];
                const thismatrix_disk::tm_u128 uv2 =
                    static_cast<thismatrix_disk::tm_u128>(uv) *
                    static_cast<thismatrix_disk::tm_u128>(uv);
                for (int vr : vlist) {
                  auto& st = acc[static_cast<std::size_t>(vr)];
                  st.sum += uv;
                  st.sum2 += uv2;
                  ++st.nnz;
                }
              }
            }
          }
        });

    const thismatrix_disk::tm_u128 n_u128 =
        static_cast<thismatrix_disk::tm_u128>(view_ncol);
    const double n_d = static_cast<double>(view_ncol);
    double* mup = REAL(out_mu);
    double* m2p = REAL(out_m2);
    double* nnzp = REAL(out_nnz);
    thismatrix_parallel::parallel_for_static(
        nr_sz, threads, [&](int, std::size_t r_beg, std::size_t r_end) {
          for (std::size_t r = r_beg; r < r_end; ++r) {
            uint64_t s1 = 0;
            uint64_t nz = 0;
            thismatrix_disk::tm_u128 s2 = 0;
            for (int t = 0; t < threads; ++t) {
              const auto& st = thr_acc[static_cast<std::size_t>(t)][r];
              s1 += st.sum;
              nz += st.nnz;
              s2 += st.sum2;
            }
            nnzp[r] = static_cast<double>(nz);
            if (nz > 0 && view_ncol > 0) {
              mup[r] = static_cast<double>(s1) / n_d;
              const thismatrix_disk::tm_u128 num =
                  n_u128 * s2 - static_cast<thismatrix_disk::tm_u128>(s1) *
                                    static_cast<thismatrix_disk::tm_u128>(s1);
              m2p[r] = static_cast<double>(num) / n_d;
            } else {
              mup[r] = 0.0;
              m2p[r] = 0.0;
            }
          }
        });
    return List::create(Named("mean") = out_mu, Named("m2") = out_m2,
                        Named("nnz") = out_nnz);
  }
#endif

  const auto super_blocks = thismatrix_disk::build_super_blocks(plan, 2048);
  const std::size_t n_sb = super_blocks.size();
  const int threads = omp_thread_count(n_threads, static_cast<int>(n_sb));
  const thismatrix_disk::EntryTransform entry_value(transform_code, col_scale, meta.hdr.nrow);
  const double* cscale_p = col_scale.size() > 0 ? REAL(col_scale) : nullptr;
  thismatrix_disk::ParallelFileReader reader(
      thismatrix_disk::join_path(path, "data.bin"), threads);

  const std::size_t nr_sz = static_cast<std::size_t>(nr);
  const std::size_t per_blk =
      std::max<std::size_t>(1, nr_sz * (3 * sizeof(double) + sizeof(uint64_t)));
  const std::size_t batch_k = std::max<std::size_t>(
      1,
      std::min<std::size_t>(
          n_sb, std::min<std::size_t>(
                    16, std::max<std::size_t>(static_cast<std::size_t>(threads),
                                              (32ULL << 20) / per_blk))));

  std::vector<std::vector<double>> blk_sum(batch_k, std::vector<double>(nr_sz));
  std::vector<std::vector<double>> blk_mu(batch_k, std::vector<double>(nr_sz));
  std::vector<std::vector<double>> blk_m2(batch_k, std::vector<double>(nr_sz));
  std::vector<std::vector<uint64_t>> blk_nnz(batch_k,
                                             std::vector<uint64_t>(nr_sz));
  std::vector<double> blk_n(batch_k, 0.0);

  std::vector<std::vector<uint8_t>> raw_idx_buf(
      static_cast<std::size_t>(threads));
  std::vector<std::vector<uint8_t>> raw_val_buf(
      static_cast<std::size_t>(threads));
  std::vector<thismatrix_disk::DecodedBlockCompact> blk_buf(
      static_cast<std::size_t>(threads));
  std::vector<std::vector<double>> thr_first(static_cast<std::size_t>(threads),
                                             std::vector<double>(nr_sz));
  std::vector<std::vector<uint8_t>> thr_eq(static_cast<std::size_t>(threads),
                                           std::vector<uint8_t>(nr_sz));
  std::vector<std::vector<double>> thr_sub_sum(
      static_cast<std::size_t>(threads), std::vector<double>(nr_sz));
  std::vector<std::vector<double>> thr_sub_mu(static_cast<std::size_t>(threads),
                                              std::vector<double>(nr_sz));
  std::vector<std::vector<double>> thr_sub_m2(static_cast<std::size_t>(threads),
                                              std::vector<double>(nr_sz));
  std::vector<std::vector<uint32_t>> thr_sub_nnz(
      static_cast<std::size_t>(threads), std::vector<uint32_t>(nr_sz));
  std::vector<std::vector<std::pair<int, double>>> thr_kept(
      static_cast<std::size_t>(threads));

  std::vector<double> tot_sum(nr_sz, 0.0);
  double* mup = REAL(out_mu);
  double* m2p = REAL(out_m2);
  double* nnzp = REAL(out_nnz);
  double n_tot = 0.0;

  for (std::size_t s0 = 0; s0 < n_sb; s0 += batch_k) {
    Rcpp::checkUserInterrupt();
    const std::size_t cnt = std::min(batch_k, n_sb - s0);
    thismatrix_parallel::parallel_for_dynamic(
        cnt, threads, [&](int tid, std::size_t bi) {
          const auto range = super_blocks[s0 + bi];
          const std::size_t ut = static_cast<std::size_t>(tid);
          auto& blk = blk_buf[ut];

          auto& b_sum = blk_sum[bi];
          auto& b_mu = blk_mu[bi];
          auto& b_m2 = blk_m2[bi];
          auto& b_nnz = blk_nnz[bi];
          auto& b_first = thr_first[ut];
          auto& b_eq = thr_eq[ut];

          std::fill(b_sum.begin(), b_sum.end(), 0.0);
          std::fill(b_mu.begin(), b_mu.end(), 0.0);
          std::fill(b_m2.begin(), b_m2.end(), 0.0);
          std::fill(b_nnz.begin(), b_nnz.end(), 0);
          double sb_n = 0.0;

          const bool multi_blk = (range.second - range.first > 1);
          auto& s_sum = thr_sub_sum[ut];
          auto& s_mu = thr_sub_mu[ut];
          auto& s_m2 = thr_sub_m2[ut];
          auto& s_nnz = thr_sub_nnz[ut];
          auto& kept = thr_kept[ut];

          for (std::size_t pi = range.first; pi < range.second; ++pi) {
            const auto& sel = plan[pi];
            const uint64_t nb_u64 = static_cast<uint64_t>(sel.cols.size());
            if (nb_u64 == 0) continue;
            const double nb = static_cast<double>(nb_u64);
            thismatrix_disk::decode_block_compact(meta, reader, sel.block_id,
                                                  raw_idx_buf[ut],
                                                  raw_val_buf[ut], blk, tid);

            double* cur_sum = multi_blk ? s_sum.data() : b_sum.data();
            double* cur_mu = multi_blk ? s_mu.data() : b_mu.data();
            double* cur_m2 = multi_blk ? s_m2.data() : b_m2.data();
            uint32_t* cur_nnz32 = s_nnz.data();
            std::fill(s_nnz.begin(), s_nnz.end(), 0u);
            std::fill(b_eq.begin(), b_eq.end(), 1);
            if (multi_blk) {
              std::fill(s_sum.begin(), s_sum.end(), 0.0);
              std::fill(s_m2.begin(), s_m2.end(), 0.0);
            }

            if (transform_code == thismatrix_disk::kTransformNone) {
              if (meta.hdr.dtype == thismatrix_disk::kDtypeUint32) {
                const uint32_t* r_arr = blk.row_idx.data();
                const uint32_t* v_arr = blk.val_u32.data();
                for (const auto& pair_c : sel.cols) {
                  const uint32_t lc = pair_c.first;
                  const uint32_t k0 = blk.col_ptr[lc];
                  const uint32_t k1 = blk.col_ptr[lc + 1];
                  if (rp.identity) {
                    for (uint32_t k = k0; k < k1; ++k) {
                      const uint32_t br = r_arr[k];
                      const double v = static_cast<double>(v_arr[k]);
                      if (cur_nnz32[br] == 0)
                        b_first[br] = v;
                      else if (v != b_first[br])
                        b_eq[br] = 0;
                      cur_sum[br] += v;
                      ++cur_nnz32[br];
                    }
                  } else if (!rp.has_duplicates) {
                    for (uint32_t k = k0; k < k1; ++k) {
                      const int vr = rp.single_map[r_arr[k]];
                      if (vr < 0) continue;
                      const double v = static_cast<double>(v_arr[k]);
                      if (cur_nnz32[vr] == 0)
                        b_first[vr] = v;
                      else if (v != b_first[vr])
                        b_eq[vr] = 0;
                      cur_sum[vr] += v;
                      ++cur_nnz32[vr];
                    }
                  } else {
                    for (uint32_t k = k0; k < k1; ++k) {
                      const auto& vlist = rp.multi_map[r_arr[k]];
                      if (vlist.empty()) continue;
                      const double v = static_cast<double>(v_arr[k]);
                      for (int vr : vlist) {
                        if (cur_nnz32[vr] == 0)
                          b_first[vr] = v;
                        else if (v != b_first[vr])
                          b_eq[vr] = 0;
                        cur_sum[vr] += v;
                        ++cur_nnz32[vr];
                      }
                    }
                  }
                }
                for (int r = 0; r < nr; ++r) {
                  if (cur_nnz32[r] == 0)
                    cur_mu[r] = 0.0;
                  else if (static_cast<uint64_t>(cur_nnz32[r]) == nb_u64 &&
                           b_eq[r])
                    cur_mu[r] = b_first[r];
                  else
                    cur_mu[r] = cur_sum[r] / nb;
                }
                for (const auto& pair_c : sel.cols) {
                  const uint32_t lc = pair_c.first;
                  const uint32_t k0 = blk.col_ptr[lc];
                  const uint32_t k1 = blk.col_ptr[lc + 1];
                  if (rp.identity) {
                    for (uint32_t k = k0; k < k1; ++k) {
                      const uint32_t br = r_arr[k];
                      if (static_cast<uint64_t>(cur_nnz32[br]) == nb_u64 &&
                          b_eq[br])
                        continue;
                      const double d =
                          static_cast<double>(v_arr[k]) - cur_mu[br];
                      cur_m2[br] += d * d;
                    }
                  } else if (!rp.has_duplicates) {
                    for (uint32_t k = k0; k < k1; ++k) {
                      const int vr = rp.single_map[r_arr[k]];
                      if (vr >= 0 &&
                          !(static_cast<uint64_t>(cur_nnz32[vr]) == nb_u64 &&
                            b_eq[vr])) {
                        const double d =
                            static_cast<double>(v_arr[k]) - cur_mu[vr];
                        cur_m2[vr] += d * d;
                      }
                    }
                  } else {
                    for (uint32_t k = k0; k < k1; ++k) {
                      const auto& vlist = rp.multi_map[r_arr[k]];
                      if (vlist.empty()) continue;
                      const double v = static_cast<double>(v_arr[k]);
                      for (int vr : vlist) {
                        if (static_cast<uint64_t>(cur_nnz32[vr]) == nb_u64 &&
                            b_eq[vr])
                          continue;
                        const double d = v - cur_mu[vr];
                        cur_m2[vr] += d * d;
                      }
                    }
                  }
                }
              } else {
                for (const auto& pair_c : sel.cols) {
                  const uint32_t lc = pair_c.first;
                  const uint32_t k0 = blk.col_ptr[lc];
                  const uint32_t k1 = blk.col_ptr[lc + 1];
                  if (rp.identity) {
                    for (uint32_t k = k0; k < k1; ++k) {
                      const uint32_t br = blk.row_idx[k];
                      const double v = blk.val_at(k);
                      if (cur_nnz32[br] == 0)
                        b_first[br] = v;
                      else if (v != b_first[br])
                        b_eq[br] = 0;
                      cur_sum[br] += v;
                      ++cur_nnz32[br];
                    }
                  } else if (!rp.has_duplicates) {
                    for (uint32_t k = k0; k < k1; ++k) {
                      const int vr = rp.single_map[blk.row_idx[k]];
                      if (vr < 0) continue;
                      const double v = blk.val_at(k);
                      if (cur_nnz32[vr] == 0)
                        b_first[vr] = v;
                      else if (v != b_first[vr])
                        b_eq[vr] = 0;
                      cur_sum[vr] += v;
                      ++cur_nnz32[vr];
                    }
                  } else {
                    for (uint32_t k = k0; k < k1; ++k) {
                      const auto& vlist = rp.multi_map[blk.row_idx[k]];
                      if (vlist.empty()) continue;
                      const double v = blk.val_at(k);
                      for (int vr : vlist) {
                        if (cur_nnz32[vr] == 0)
                          b_first[vr] = v;
                        else if (v != b_first[vr])
                          b_eq[vr] = 0;
                        cur_sum[vr] += v;
                        ++cur_nnz32[vr];
                      }
                    }
                  }
                }
                for (int r = 0; r < nr; ++r) {
                  if (cur_nnz32[r] == 0)
                    cur_mu[r] = 0.0;
                  else if (static_cast<uint64_t>(cur_nnz32[r]) == nb_u64 &&
                           b_eq[r])
                    cur_mu[r] = b_first[r];
                  else
                    cur_mu[r] = cur_sum[r] / nb;
                }
                for (const auto& pair_c : sel.cols) {
                  const uint32_t lc = pair_c.first;
                  const uint32_t k0 = blk.col_ptr[lc];
                  const uint32_t k1 = blk.col_ptr[lc + 1];
                  if (rp.identity) {
                    for (uint32_t k = k0; k < k1; ++k) {
                      const uint32_t br = blk.row_idx[k];
                      if (static_cast<uint64_t>(cur_nnz32[br]) == nb_u64 &&
                          b_eq[br])
                        continue;
                      const double d = blk.val_at(k) - cur_mu[br];
                      cur_m2[br] += d * d;
                    }
                  } else if (!rp.has_duplicates) {
                    for (uint32_t k = k0; k < k1; ++k) {
                      const int vr = rp.single_map[blk.row_idx[k]];
                      if (vr >= 0 &&
                          !(static_cast<uint64_t>(cur_nnz32[vr]) == nb_u64 &&
                            b_eq[vr])) {
                        const double d = blk.val_at(k) - cur_mu[vr];
                        cur_m2[vr] += d * d;
                      }
                    }
                  } else {
                    for (uint32_t k = k0; k < k1; ++k) {
                      const auto& vlist = rp.multi_map[blk.row_idx[k]];
                      if (vlist.empty()) continue;
                      const double v = blk.val_at(k);
                      for (int vr : vlist) {
                        if (static_cast<uint64_t>(cur_nnz32[vr]) == nb_u64 &&
                            b_eq[vr])
                          continue;
                        const double d = v - cur_mu[vr];
                        cur_m2[vr] += d * d;
                      }
                    }
                  }
                }
              }
            } else {
              kept.clear();
              for (const auto& pair_c : sel.cols) {
                const uint32_t lc = pair_c.first;
                const double cs = cscale_p ? cscale_p[pair_c.second] : 1.0;
                const uint32_t k0 = blk.col_ptr[lc];
                const uint32_t k1 = blk.col_ptr[lc + 1];
                if (rp.identity) {
                  for (uint32_t k = k0; k < k1; ++k) {
                    const double v = entry_value(blk.val_at(k), cs, blk.row_idx[k]);
                    if (v == 0.0) continue;
                    const int vr = static_cast<int>(blk.row_idx[k]);
                    if (cur_nnz32[vr] == 0)
                      b_first[vr] = v;
                    else if (v != b_first[vr])
                      b_eq[vr] = 0;
                    cur_sum[vr] += v;
                    ++cur_nnz32[vr];
                    kept.emplace_back(vr, v);
                  }
                } else if (!rp.has_duplicates) {
                  for (uint32_t k = k0; k < k1; ++k) {
                    const int vr = rp.single_map[blk.row_idx[k]];
                    if (vr < 0) continue;
                    const double v = entry_value(blk.val_at(k), cs, blk.row_idx[k]);
                    if (v == 0.0) continue;
                    if (cur_nnz32[vr] == 0)
                      b_first[vr] = v;
                    else if (v != b_first[vr])
                      b_eq[vr] = 0;
                    cur_sum[vr] += v;
                    ++cur_nnz32[vr];
                    kept.emplace_back(vr, v);
                  }
                } else {
                  for (uint32_t k = k0; k < k1; ++k) {
                    const auto& vlist = rp.multi_map[blk.row_idx[k]];
                    if (vlist.empty()) continue;
                    const double v = entry_value(blk.val_at(k), cs, blk.row_idx[k]);
                    if (v == 0.0) continue;
                    for (int vr : vlist) {
                      if (cur_nnz32[vr] == 0)
                        b_first[vr] = v;
                      else if (v != b_first[vr])
                        b_eq[vr] = 0;
                      cur_sum[vr] += v;
                      ++cur_nnz32[vr];
                      kept.emplace_back(vr, v);
                    }
                  }
                }
              }
              for (int r = 0; r < nr; ++r) {
                if (cur_nnz32[r] == 0)
                  cur_mu[r] = 0.0;
                else if (static_cast<uint64_t>(cur_nnz32[r]) == nb_u64 &&
                         b_eq[r])
                  cur_mu[r] = b_first[r];
                else
                  cur_mu[r] = cur_sum[r] / nb;
              }
              for (const auto& kv : kept) {
                const int vr = kv.first;
                if (static_cast<uint64_t>(cur_nnz32[vr]) == nb_u64 && b_eq[vr])
                  continue;
                const double d = kv.second - cur_mu[vr];
                cur_m2[vr] += d * d;
              }
            }

            for (int r = 0; r < nr; ++r) {
              if (cur_nnz32[r] > 0 &&
                  !(static_cast<uint64_t>(cur_nnz32[r]) == nb_u64 && b_eq[r])) {
                cur_m2[r] += cur_mu[r] * cur_mu[r] *
                             (nb - static_cast<double>(cur_nnz32[r]));
              }
            }

            if (!multi_blk) {
              for (int r = 0; r < nr; ++r)
                b_nnz[r] = static_cast<uint64_t>(cur_nnz32[r]);
              sb_n = nb;
            } else if (sb_n == 0.0) {
              for (int r = 0; r < nr; ++r) {
                b_sum[r] = cur_sum[r];
                b_mu[r] = cur_mu[r];
                b_m2[r] = cur_m2[r];
                b_nnz[r] = static_cast<uint64_t>(cur_nnz32[r]);
              }
              sb_n = nb;
            } else {
              const double n_new = sb_n + nb;
              const double sb_ratio = nb / n_new;
              const double c_factor = sb_n * sb_ratio;
              for (int r = 0; r < nr; ++r) {
                b_sum[r] += cur_sum[r];
                b_nnz[r] += static_cast<uint64_t>(cur_nnz32[r]);
                const double delta = cur_mu[r] - b_mu[r];
                b_mu[r] += delta * sb_ratio;
                b_m2[r] += cur_m2[r] + delta * delta * c_factor;
              }
              sb_n = n_new;
            }
          }
          blk_n[bi] = sb_n;
        });

    const double base_n = n_tot;
    double batch_n_sum = 0.0;
    for (std::size_t bi = 0; bi < cnt; ++bi) batch_n_sum += blk_n[bi];

    thismatrix_parallel::parallel_for_static(
        nr_sz, threads, [&](int, std::size_t r_beg, std::size_t r_end) {
          for (std::size_t r = r_beg; r < r_end; ++r) {
            double cur_n = base_n;
            double cur_sum = tot_sum[r];
            double cur_mu = mup[r];
            double cur_m2 = m2p[r];
            double cur_nnz = nnzp[r];
            for (std::size_t bi = 0; bi < cnt; ++bi) {
              const double nb = blk_n[bi];
              if (nb <= 0.0) continue;
              cur_sum += blk_sum[bi][r];
              cur_nnz += static_cast<double>(blk_nnz[bi][r]);
              if (cur_n == 0.0) {
                cur_mu = blk_mu[bi][r];
                cur_m2 = blk_m2[bi][r];
              } else {
                const double n_new = cur_n + nb;
                const double delta = blk_mu[bi][r] - cur_mu;
                const double sb = nb / n_new;
                cur_mu += delta * sb;
                cur_m2 += blk_m2[bi][r] + delta * delta * (cur_n * sb);
              }
              cur_n += nb;
            }
            tot_sum[r] = cur_sum;
            mup[r] = cur_mu;
            m2p[r] = cur_m2;
            nnzp[r] = cur_nnz;
          }
        });
    n_tot += batch_n_sum;
  }

  if (n_tot > 0.0) {
    for (int r = 0; r < nr; ++r) {
      if (nnzp[r] > 0.0) {
        mup[r] = tot_sum[static_cast<std::size_t>(r)] / n_tot;
      } else {
        mup[r] = 0.0;
      }
    }
  }
  return List::create(Named("mean") = out_mu, Named("m2") = out_m2,
                      Named("nnz") = out_nnz);
}

// [[Rcpp::export]]
NumericVector disk_vst_pass2_impl(std::string path, IntegerVector row_idx,
                                  IntegerVector col_idx, int transform_code,
                                  NumericVector col_scale, NumericVector mu,
                                  NumericVector sd, double vmax,
                                  int n_threads = 0) {
  auto meta_ptr = thismatrix_disk::get_disk_meta(path);
  const thismatrix_disk::DiskMeta& meta = *meta_ptr;
  thismatrix_disk::RowProjection rp =
      thismatrix_disk::build_row_projection(meta.hdr.nrow, row_idx);
  int view_ncol = 0;
  auto plan = thismatrix_disk::build_block_col_plan(meta, col_idx, view_ncol);
  if (transform_code && col_scale.size() != view_ncol)
    throw std::runtime_error("DiskMatrix: invalid column scales");
  const int nr = rp.view_nrow;
  if (mu.size() != nr || sd.size() != nr) {
    throw std::runtime_error("disk_vst_pass2_impl: mu/sd length mismatch");
  }
  NumericVector out(nr, 0.0);
  if (plan.empty() || nr == 0) return out;

  struct RowScale {
    double mu;
    double inv_sd;
    double raw_sd;
    uint8_t mode;
  };
  std::vector<RowScale> scales(static_cast<std::size_t>(nr));
  const double* mup = REAL(mu);
  const double* sdp = REAL(sd);
  for (int r = 0; r < nr; ++r) {
    const double s = sdp[r];
    if (s == 0.0)
      scales[static_cast<std::size_t>(r)] = {mup[r], 0.0, 0.0, 0};
    else if (std::isfinite(s) && s > 0.0 && std::isfinite(1.0 / s))
      scales[static_cast<std::size_t>(r)] = {mup[r], 1.0 / s, s, 1};
    else
      scales[static_cast<std::size_t>(r)] = {mup[r], 0.0, s, 2};
  }

  const auto super_blocks = thismatrix_disk::build_super_blocks(plan, 4096);
  const std::size_t n_sb = super_blocks.size();
  const int threads = omp_thread_count(n_threads, static_cast<int>(n_sb));
  const thismatrix_disk::EntryTransform entry_value(transform_code, col_scale, meta.hdr.nrow);
  const double* cscale_p = col_scale.size() > 0 ? REAL(col_scale) : nullptr;
  thismatrix_disk::ParallelFileReader reader(
      thismatrix_disk::join_path(path, "data.bin"), threads);

  const std::size_t nr_sz = static_cast<std::size_t>(nr);
  const std::size_t per_blk = std::max<std::size_t>(1, nr_sz * sizeof(double));
  const std::size_t batch_k = std::max<std::size_t>(
      1,
      std::min<std::size_t>(
          n_sb, std::min<std::size_t>(
                    32, std::max<std::size_t>(static_cast<std::size_t>(threads),
                                              (32ULL << 20) / per_blk))));
  std::vector<std::vector<double>> blk_ss(batch_k, std::vector<double>(nr_sz));
  std::vector<std::vector<uint8_t>> raw_idx_buf(
      static_cast<std::size_t>(threads));
  std::vector<std::vector<uint8_t>> raw_val_buf(
      static_cast<std::size_t>(threads));
  std::vector<thismatrix_disk::DecodedBlockCompact> blk_buf(
      static_cast<std::size_t>(threads));
  double* op = REAL(out);

  for (std::size_t s0 = 0; s0 < n_sb; s0 += batch_k) {
    Rcpp::checkUserInterrupt();
    const std::size_t cnt = std::min(batch_k, n_sb - s0);
    thismatrix_parallel::parallel_for_dynamic(
        cnt, threads, [&](int tid, std::size_t bi) {
          const auto range = super_blocks[s0 + bi];
          const std::size_t ut = static_cast<std::size_t>(tid);
          auto& blk = blk_buf[ut];
          double* ss = blk_ss[bi].data();
          std::fill(blk_ss[bi].begin(), blk_ss[bi].end(), 0.0);

          for (std::size_t pi = range.first; pi < range.second; ++pi) {
            const auto& sel = plan[pi];
            thismatrix_disk::decode_block_compact(
                meta, reader, sel.block_id, raw_idx_buf[ut], raw_val_buf[ut],
                blk, tid, sel.max_col);
            if (transform_code == thismatrix_disk::kTransformNone &&
                meta.hdr.dtype == thismatrix_disk::kDtypeUint32 &&
                rp.identity) {
              const uint32_t* r_arr = blk.row_idx.data();
              const uint32_t* v_arr = blk.val_u32.data();
              for (const auto& pair_c : sel.cols) {
                const uint32_t lc = pair_c.first;
                const uint32_t k0 = blk.col_ptr[lc];
                const uint32_t k1 = blk.col_ptr[lc + 1];
                for (uint32_t k = k0; k < k1; ++k) {
                  const uint32_t br = r_arr[k];
                  const RowScale& sc = scales[br];
                  if (sc.mode == 0) continue;
                  const double v = static_cast<double>(v_arr[k]);
                  double z = (sc.mode == 1) ? ((v - sc.mu) * sc.inv_sd)
                                            : ((v - sc.mu) / sc.raw_sd);
                  if (z > vmax) z = vmax;
                  ss[br] += z * z;
                }
              }
              continue;
            }
            for (const auto& pair_c : sel.cols) {
              const uint32_t lc = pair_c.first;
              const double cs = cscale_p ? cscale_p[pair_c.second] : 1.0;
              const uint32_t k0 = blk.col_ptr[lc];
              const uint32_t k1 = blk.col_ptr[lc + 1];
              if (rp.identity) {
                for (uint32_t k = k0; k < k1; ++k) {
                  const uint32_t br = blk.row_idx[k];
                  const RowScale& sc = scales[br];
                  if (sc.mode == 0) continue;
                  const double v = entry_value(blk.val_at(k), cs, blk.row_idx[k]);
                  if (transform_code != thismatrix_disk::kTransformNone &&
                      v == 0.0)
                    continue;
                  double z = (sc.mode == 1) ? ((v - sc.mu) * sc.inv_sd)
                                            : ((v - sc.mu) / sc.raw_sd);
                  if (z > vmax) z = vmax;
                  ss[br] += z * z;
                }
              } else if (!rp.has_duplicates) {
                for (uint32_t k = k0; k < k1; ++k) {
                  const int vr = rp.single_map[blk.row_idx[k]];
                  if (vr < 0) continue;
                  const RowScale& sc = scales[static_cast<std::size_t>(vr)];
                  if (sc.mode == 0) continue;
                  const double v = entry_value(blk.val_at(k), cs, blk.row_idx[k]);
                  if (transform_code != thismatrix_disk::kTransformNone &&
                      v == 0.0)
                    continue;
                  double z = (sc.mode == 1) ? ((v - sc.mu) * sc.inv_sd)
                                            : ((v - sc.mu) / sc.raw_sd);
                  if (z > vmax) z = vmax;
                  ss[vr] += z * z;
                }
              } else {
                for (uint32_t k = k0; k < k1; ++k) {
                  const auto& vlist = rp.multi_map[blk.row_idx[k]];
                  if (vlist.empty()) continue;
                  const double v = entry_value(blk.val_at(k), cs, blk.row_idx[k]);
                  if (transform_code != thismatrix_disk::kTransformNone &&
                      v == 0.0)
                    continue;
                  for (int vr : vlist) {
                    const RowScale& sc = scales[static_cast<std::size_t>(vr)];
                    if (sc.mode == 0) continue;
                    double z = (sc.mode == 1) ? ((v - sc.mu) * sc.inv_sd)
                                              : ((v - sc.mu) / sc.raw_sd);
                    if (z > vmax) z = vmax;
                    ss[vr] += z * z;
                  }
                }
              }
            }
          }
        });

    thismatrix_parallel::parallel_for_static(
        nr_sz, threads, [&](int, std::size_t r_beg, std::size_t r_end) {
          for (std::size_t r = r_beg; r < r_end; ++r) {
            double acc = op[r];
            for (std::size_t bi = 0; bi < cnt; ++bi) acc += blk_ss[bi][r];
            op[r] = acc;
          }
        });
  }
  return out;
}

// [[Rcpp::export]]
List disk_pca_gram_impl(std::string path, IntegerVector row_idx,
                        IntegerVector col_idx, int transform_code,
                        NumericVector col_scale, NumericVector mu,
                        NumericVector sd, bool do_center = true,
                        bool do_scale = true, double scale_max = 10.0,
                        int n_threads = 0) {
  auto meta_ptr = thismatrix_disk::get_disk_meta(path);
  const thismatrix_disk::DiskMeta& meta = *meta_ptr;
  thismatrix_disk::RowProjection rp =
      thismatrix_disk::build_row_projection(meta.hdr.nrow, row_idx);
  int view_ncol = 0;
  auto plan = thismatrix_disk::build_block_col_plan(meta, col_idx, view_ncol);
  if (transform_code && col_scale.size() != view_ncol)
    throw std::runtime_error("DiskMatrix: invalid column scales");
  const int nf = rp.view_nrow;
  if (nf < 1 || mu.size() != nf || sd.size() != nf) {
    throw std::runtime_error("disk_pca_gram_impl: invalid dimensions");
  }
  if (plan.empty()) {
    return List::create(Named("gram") = arma::mat(nf, nf, arma::fill::zeros),
                        Named("row_sum") = NumericVector(nf, 0.0));
  }

  std::vector<double> inv_sd(static_cast<std::size_t>(nf), 1.0);
  std::vector<double> zero_val(static_cast<std::size_t>(nf), 0.0);
  const bool do_clip = do_scale && std::isfinite(scale_max) && scale_max > 0.0;
  const double* mup = REAL(mu);
  const double* sdp = REAL(sd);
  double max_abs_z0 = 0.0;
  for (int r = 0; r < nf; ++r) {
    const double m = do_center ? mup[r] : 0.0;
    const double s = (do_scale && sdp[r] > 0.0 && std::isfinite(sdp[r]))
                         ? (1.0 / sdp[r])
                         : 1.0;
    inv_sd[static_cast<std::size_t>(r)] = s;
    double z0 = -m * s;
    if (do_clip && z0 > scale_max) z0 = scale_max;
    zero_val[static_cast<std::size_t>(r)] = z0;
    max_abs_z0 = std::max(max_abs_z0, std::abs(z0));
  }

  {
    arma::mat tiny(1, 1, arma::fill::zeros), gtiny(1, 1, arma::fill::zeros);
    thismatrix_blas::cblas_dsyrk_accumulate(tiny, gtiny, false, false);
  }
  const int threads =
      omp_thread_count(n_threads, static_cast<int>(plan.size()));
  thismatrix_blas::BlasThreadGuard blas_guard(1);

  const thismatrix_disk::EntryTransform entry_value(transform_code, col_scale, meta.hdr.nrow);
  const double* cscale_p = col_scale.size() > 0 ? REAL(col_scale) : nullptr;
  thismatrix_disk::ParallelFileReader reader(
      thismatrix_disk::join_path(path, "data.bin"), threads);

  const bool allow_sparse =
      (!rp.has_duplicates && max_abs_z0 <= 10.0 && nf >= 64);
  const bool ordered_rows = (rp.identity || rp.strictly_increasing);
  const std::size_t sparse_thresh =
      static_cast<std::size_t>(std::min(nf / 7, 256));
  constexpr int kTileCols = 512;

  std::vector<arma::mat> thr_gram(static_cast<std::size_t>(threads));
  std::vector<std::vector<double>> thr_sdelta(
      static_cast<std::size_t>(threads),
      std::vector<double>(static_cast<std::size_t>(nf), 0.0));
  std::vector<std::vector<double>> thr_rsum_dense(
      static_cast<std::size_t>(threads),
      std::vector<double>(static_cast<std::size_t>(nf), 0.0));
  std::vector<uint64_t> thr_nsparse(static_cast<std::size_t>(threads), 0);
  std::vector<uint64_t> thr_ndense(static_cast<std::size_t>(threads), 0);
  for (int t = 0; t < threads; ++t) {
    thr_gram[static_cast<std::size_t>(t)].zeros(nf, nf);
  }

  std::vector<std::vector<uint8_t>> raw_idx_buf(
      static_cast<std::size_t>(threads));
  std::vector<std::vector<uint8_t>> raw_val_buf(
      static_cast<std::size_t>(threads));
  std::vector<thismatrix_disk::DecodedBlockCompact> blk_buf(
      static_cast<std::size_t>(threads));
  std::vector<arma::mat> thr_tile(static_cast<std::size_t>(threads));
  std::vector<int> thr_tile_pos(static_cast<std::size_t>(threads), 0);
  std::vector<std::vector<std::pair<int, double>>> thr_pairs(
      static_cast<std::size_t>(threads));

  auto flush_tile = [&](int tid) {
    const std::size_t ut = static_cast<std::size_t>(tid);
    const int tc = thr_tile_pos[ut];
    if (tc <= 0) return;
    arma::mat sub_tile(thr_tile[ut].memptr(), nf, tc, false, true);
    if (!thismatrix_blas::cblas_dsyrk_accumulate(sub_tile, thr_gram[ut], true,
                                                 false)) {
      thr_gram[ut] += sub_tile * sub_tile.t();
    }
    thr_tile_pos[ut] = 0;
  };

  thismatrix_parallel::parallel_for_dynamic(
      plan.size(), threads, [&](int tid, std::size_t pi) {
        const auto& sel = plan[pi];
        const std::size_t ut = static_cast<std::size_t>(tid);
        auto& blk = blk_buf[ut];
        thismatrix_disk::decode_block_compact(meta, reader, sel.block_id,
                                              raw_idx_buf[ut], raw_val_buf[ut],
                                              blk, tid, sel.max_col);
        double* gptr = thr_gram[ut].memptr();
        double* sdelta = thr_sdelta[ut].data();
        double* rsum_d = thr_rsum_dense[ut].data();
        auto& pairs = thr_pairs[ut];

        for (const auto& pair_c : sel.cols) {
          const uint32_t lc = pair_c.first;
          const int out_c = pair_c.second;
          const double cs = cscale_p ? cscale_p[out_c] : 1.0;
          const uint32_t k0 = blk.col_ptr[lc];
          const uint32_t k1 = blk.col_ptr[lc + 1];

          if (!rp.has_duplicates) {
            pairs.clear();
            if (rp.identity) {
              for (uint32_t k = k0; k < k1; ++k) {
                const int vr = static_cast<int>(blk.row_idx[k]);
                const double v = entry_value(blk.val_at(k), cs, blk.row_idx[k]);
                if (transform_code != thismatrix_disk::kTransformNone &&
                    v == 0.0)
                  continue;
                double z = (v - (do_center ? mup[vr] : 0.0)) *
                           inv_sd[static_cast<std::size_t>(vr)];
                if (do_clip && z > scale_max) z = scale_max;
                const double dz = z - zero_val[static_cast<std::size_t>(vr)];
                if (dz != 0.0) pairs.emplace_back(vr, dz);
              }
            } else {
              for (uint32_t k = k0; k < k1; ++k) {
                const int vr = rp.single_map[blk.row_idx[k]];
                if (vr < 0) continue;
                const double v = entry_value(blk.val_at(k), cs, blk.row_idx[k]);
                if (transform_code != thismatrix_disk::kTransformNone &&
                    v == 0.0)
                  continue;
                double z = (v - (do_center ? mup[vr] : 0.0)) *
                           inv_sd[static_cast<std::size_t>(vr)];
                if (do_clip && z > scale_max) z = scale_max;
                const double dz = z - zero_val[static_cast<std::size_t>(vr)];
                if (dz != 0.0) pairs.emplace_back(vr, dz);
              }
            }

            const std::size_t m = pairs.size();
            if (allow_sparse && m <= sparse_thresh) {
              ++thr_nsparse[ut];
              if (ordered_rows) {
                for (std::size_t a = 0; a < m; ++a) {
                  const int ra = pairs[a].first;
                  const double da = pairs[a].second;
                  sdelta[ra] += da;
                  double* gcol = gptr + static_cast<std::size_t>(ra) * nf;
                  for (std::size_t b = a; b < m; ++b) {
                    gcol[pairs[b].first] += da * pairs[b].second;
                  }
                }
              } else {
                for (std::size_t a = 0; a < m; ++a) {
                  const int ra = pairs[a].first;
                  const double da = pairs[a].second;
                  sdelta[ra] += da;
                  for (std::size_t b = a; b < m; ++b) {
                    const int rb = pairs[b].first;
                    const int r_lo = ra <= rb ? ra : rb;
                    const int r_hi = ra <= rb ? rb : ra;
                    gptr[static_cast<std::size_t>(r_lo) * nf + r_hi] +=
                        da * pairs[b].second;
                  }
                }
              }
            } else {
              if (thr_tile[ut].n_elem == 0)
                thr_tile[ut].set_size(nf, kTileCols);
              double* dst = thr_tile[ut].colptr(thr_tile_pos[ut]);
              std::memcpy(dst, zero_val.data(),
                          static_cast<std::size_t>(nf) * sizeof(double));
              for (std::size_t a = 0; a < m; ++a) {
                const int vr = pairs[a].first;
                const double dz = pairs[a].second;
                dst[vr] = zero_val[static_cast<std::size_t>(vr)] + dz;
                rsum_d[vr] += dz;
              }
              ++thr_ndense[ut];
              if (++thr_tile_pos[ut] == kTileCols) flush_tile(tid);
            }
          } else {
            if (thr_tile[ut].n_elem == 0) thr_tile[ut].set_size(nf, kTileCols);
            double* dst = thr_tile[ut].colptr(thr_tile_pos[ut]);
            std::memcpy(dst, zero_val.data(),
                        static_cast<std::size_t>(nf) * sizeof(double));
            for (uint32_t k = k0; k < k1; ++k) {
              const auto& vlist = rp.multi_map[blk.row_idx[k]];
              if (vlist.empty()) continue;
              const double v = entry_value(blk.val_at(k), cs, blk.row_idx[k]);
              if (transform_code != thismatrix_disk::kTransformNone && v == 0.0)
                continue;
              for (int vr : vlist) {
                double z = (v - (do_center ? mup[vr] : 0.0)) *
                           inv_sd[static_cast<std::size_t>(vr)];
                if (do_clip && z > scale_max) z = scale_max;
                dst[vr] = z;
              }
            }
            for (int r = 0; r < nf; ++r) rsum_d[r] += dst[r];
            if (++thr_tile_pos[ut] == kTileCols) flush_tile(tid);
          }
        }
      });

  thismatrix_parallel::parallel_for_static(
      static_cast<std::size_t>(threads), threads,
      [&](int tid, std::size_t beg, std::size_t end) {
        (void)tid;
        for (std::size_t t = beg; t < end; ++t) flush_tile(static_cast<int>(t));
      });

  arma::mat gram_total(nf, nf, arma::fill::zeros);
  NumericVector row_sum(nf, 0.0);
  double* rsp = REAL(row_sum);
  std::vector<double> tot_sdelta(static_cast<std::size_t>(nf), 0.0);
  uint64_t total_nsparse = 0;
  uint64_t total_ndense = 0;
  for (int t = 0; t < threads; ++t) {
    const std::size_t ut = static_cast<std::size_t>(t);
    total_nsparse += thr_nsparse[ut];
    total_ndense += thr_ndense[ut];
    for (int r = 0; r < nf; ++r) {
      tot_sdelta[static_cast<std::size_t>(r)] +=
          thr_sdelta[ut][static_cast<std::size_t>(r)];
      rsp[r] += thr_rsum_dense[ut][static_cast<std::size_t>(r)];
    }
  }
  if (!rp.has_duplicates) {
    const double n_all = static_cast<double>(total_nsparse + total_ndense);
    for (int r = 0; r < nf; ++r) {
      rsp[r] += n_all * zero_val[static_cast<std::size_t>(r)] +
                tot_sdelta[static_cast<std::size_t>(r)];
    }
  }

  const double ns_d = static_cast<double>(total_nsparse);
  double* gt_ptr = gram_total.memptr();
  thismatrix_parallel::parallel_for_static(
      static_cast<std::size_t>(nf), threads,
      [&](int, std::size_t c_beg, std::size_t c_end) {
        for (std::size_t c = c_beg; c < c_end; ++c) {
          double* dst_col = gt_ptr + c * static_cast<std::size_t>(nf);
          for (int t = 0; t < threads; ++t) {
            const double* src_col =
                thr_gram[static_cast<std::size_t>(t)].colptr(
                    static_cast<arma::uword>(c));
            for (std::size_t r = c; r < static_cast<std::size_t>(nf); ++r) {
              dst_col[r] += src_col[r];
            }
          }
          if (total_nsparse > 0) {
            const double zc = zero_val[c];
            const double sc = tot_sdelta[c];
            const double ns_zc = ns_d * zc;
            for (std::size_t r = c; r < static_cast<std::size_t>(nf); ++r) {
              dst_col[r] += (ns_zc + sc) * zero_val[r] + zc * tot_sdelta[r];
            }
          }
        }
      });

  for (int c = 0; c < nf; ++c) {
    for (int r = c + 1; r < nf; ++r) {
      gram_total(c, r) = gram_total(r, c);
    }
  }
  return List::create(Named("gram") = gram_total, Named("row_sum") = row_sum);
}

// [[Rcpp::export]]
NumericMatrix disk_pca_project_impl(std::string path, IntegerVector row_idx,
                                    IntegerVector col_idx, int transform_code,
                                    NumericVector col_scale, NumericVector mu,
                                    NumericVector sd, bool do_center,
                                    bool do_scale, double scale_max,
                                    NumericMatrix loadings_mat,
                                    int n_threads = 0) {
  auto meta_ptr = thismatrix_disk::get_disk_meta(path);
  const thismatrix_disk::DiskMeta& meta = *meta_ptr;
  thismatrix_disk::RowProjection rp =
      thismatrix_disk::build_row_projection(meta.hdr.nrow, row_idx);
  int view_ncol = 0;
  auto plan = thismatrix_disk::build_block_col_plan(meta, col_idx, view_ncol);
  if (transform_code && col_scale.size() != view_ncol)
    throw std::runtime_error("DiskMatrix: invalid column scales");
  const int nf = rp.view_nrow;
  const int npcs = loadings_mat.ncol();
  if (loadings_mat.nrow() != nf || mu.size() != nf || sd.size() != nf) {
    throw std::runtime_error("disk_pca_project_impl: dimension mismatch");
  }

  std::vector<double> inv_sd(static_cast<std::size_t>(nf), 1.0);
  std::vector<double> zero_val(static_cast<std::size_t>(nf), 0.0);
  const bool do_clip = do_scale && std::isfinite(scale_max) && scale_max > 0.0;
  const double* mup = REAL(mu);
  const double* sdp = REAL(sd);
  for (int r = 0; r < nf; ++r) {
    const double m = do_center ? mup[r] : 0.0;
    const double s = (do_scale && sdp[r] > 0.0 && std::isfinite(sdp[r]))
                         ? (1.0 / sdp[r])
                         : 1.0;
    inv_sd[static_cast<std::size_t>(r)] = s;
    double z0 = -m * s;
    if (do_clip && z0 > scale_max) z0 = scale_max;
    zero_val[static_cast<std::size_t>(r)] = z0;
  }

  const double* L = REAL(loadings_mat);
  std::vector<double> base_proj(static_cast<std::size_t>(npcs), 0.0);
  for (int k = 0; k < npcs; ++k) {
    const double* lcol = L + static_cast<std::size_t>(k) * nf;
    double acc = 0.0;
    for (int r = 0; r < nf; ++r)
      acc += zero_val[static_cast<std::size_t>(r)] * lcol[r];
    base_proj[static_cast<std::size_t>(k)] = acc;
  }
  std::vector<double> Lt(static_cast<std::size_t>(nf) * npcs);
  for (int k = 0; k < npcs; ++k) {
    const double* lcol = L + static_cast<std::size_t>(k) * nf;
    for (int r = 0; r < nf; ++r) {
      Lt[static_cast<std::size_t>(r) * npcs + k] = lcol[r];
    }
  }

  NumericMatrix emb(view_ncol, npcs);
  if (plan.empty() || view_ncol == 0) return emb;
  double* ep = REAL(emb);
  const thismatrix_disk::EntryTransform entry_value(transform_code, col_scale, meta.hdr.nrow);
  const double* cscale_p = col_scale.size() > 0 ? REAL(col_scale) : nullptr;
  const int threads =
      omp_thread_count(n_threads, static_cast<int>(plan.size()));
  thismatrix_disk::ParallelFileReader reader(
      thismatrix_disk::join_path(path, "data.bin"), threads);

  std::vector<std::vector<uint8_t>> raw_idx_buf(
      static_cast<std::size_t>(threads));
  std::vector<std::vector<uint8_t>> raw_val_buf(
      static_cast<std::size_t>(threads));
  std::vector<thismatrix_disk::DecodedBlockCompact> blk_buf(
      static_cast<std::size_t>(threads));
  std::vector<std::vector<double>> thr_acc(
      static_cast<std::size_t>(threads),
      std::vector<double>(static_cast<std::size_t>(npcs)));

  thismatrix_parallel::parallel_for_dynamic(
      plan.size(), threads, [&](int tid, std::size_t pi) {
        const auto& sel = plan[pi];
        const std::size_t ut = static_cast<std::size_t>(tid);
        auto& blk = blk_buf[ut];
        auto& col_acc = thr_acc[ut];
        thismatrix_disk::decode_block_compact(meta, reader, sel.block_id,
                                              raw_idx_buf[ut], raw_val_buf[ut],
                                              blk, tid, sel.max_col);
        for (const auto& pair_c : sel.cols) {
          const uint32_t lc = pair_c.first;
          const int out_c = pair_c.second;
          const double cs = cscale_p ? cscale_p[out_c] : 1.0;
          std::memcpy(col_acc.data(), base_proj.data(),
                      static_cast<std::size_t>(npcs) * sizeof(double));
          const uint32_t k0 = blk.col_ptr[lc];
          const uint32_t k1 = blk.col_ptr[lc + 1];
          auto add_row = [&](int vr, double v) {
            double z = (v - (do_center ? mup[vr] : 0.0)) *
                       inv_sd[static_cast<std::size_t>(vr)];
            if (do_clip && z > scale_max) z = scale_max;
            const double dz = z - zero_val[static_cast<std::size_t>(vr)];
            if (dz == 0.0) return;
            const double* __restrict__ lr =
                Lt.data() + static_cast<std::size_t>(vr) * npcs;
            for (int j = 0; j < npcs; ++j)
              col_acc[static_cast<std::size_t>(j)] += dz * lr[j];
          };
          if (rp.identity) {
            for (uint32_t k = k0; k < k1; ++k) {
              const double v = entry_value(blk.val_at(k), cs, blk.row_idx[k]);
              if (transform_code != thismatrix_disk::kTransformNone && v == 0.0)
                continue;
              add_row(static_cast<int>(blk.row_idx[k]), v);
            }
          } else if (!rp.has_duplicates) {
            for (uint32_t k = k0; k < k1; ++k) {
              const int vr = rp.single_map[blk.row_idx[k]];
              if (vr < 0) continue;
              const double v = entry_value(blk.val_at(k), cs, blk.row_idx[k]);
              if (transform_code != thismatrix_disk::kTransformNone && v == 0.0)
                continue;
              add_row(vr, v);
            }
          } else {
            for (uint32_t k = k0; k < k1; ++k) {
              const auto& vlist = rp.multi_map[blk.row_idx[k]];
              if (vlist.empty()) continue;
              const double v = entry_value(blk.val_at(k), cs, blk.row_idx[k]);
              if (transform_code != thismatrix_disk::kTransformNone && v == 0.0)
                continue;
              for (int vr : vlist) add_row(vr, v);
            }
          }
          for (int j = 0; j < npcs; ++j) {
            ep[static_cast<std::size_t>(j) * view_ncol + out_c] =
                col_acc[static_cast<std::size_t>(j)];
          }
        }
      });
  return emb;
}

// [[Rcpp::export]]
List disk_lsi_marginals_impl(std::string path, IntegerVector row_idx,
                             IntegerVector col_idx,
                             bool use_cached_stats = true, int n_threads = 0) {
  auto meta_ptr = thismatrix_disk::get_disk_meta(path);
  const thismatrix_disk::DiskMeta& meta = *meta_ptr;
  const bool full_view = (row_idx.size() == 0 && col_idx.size() == 0);
  if (use_cached_stats && full_view && meta.hdr.has_stats) {
    thismatrix_disk::CachedStats st = thismatrix_disk::load_cached_stats(meta);
    NumericVector rnnz(st.row_pos_nnz.size());
    for (std::size_t r = 0; r < st.row_pos_nnz.size(); ++r)
      rnnz[r] = static_cast<double>(st.row_pos_nnz[r]);
    return List::create(Named("col_sums") = NumericVector(st.col_sums.begin(),
                                                          st.col_sums.end()),
                        Named("row_sums") = NumericVector(st.row_sums.begin(),
                                                          st.row_sums.end()),
                        Named("row_nnz") = rnnz);
  }
  List res =
      disk_stats_impl(path, row_idx, col_idx, thismatrix_disk::kTransformNone,
                      NumericVector(0), use_cached_stats, n_threads);
  return List::create(Named("col_sums") = res["col_sums"],
                      Named("row_sums") = res["row_sums"],
                      Named("row_nnz") = res["row_pos_nnz"]);
}

// [[Rcpp::export]]
void disk_lsi_sketch_impl(std::string path, IntegerVector row_idx,
                          IntegerVector col_idx, NumericVector col_sums,
                          NumericVector idf_full, IntegerVector row_map,
                          int n_kept, int method, double scale_factor, int seed,
                          NumericMatrix Yt_acc, int batch_blocks = 16,
                          int n_threads = 0) {
  auto meta_ptr = thismatrix_disk::get_disk_meta(path);
  const thismatrix_disk::DiskMeta& meta = *meta_ptr;
  thismatrix_disk::RowProjection rp =
      thismatrix_disk::build_row_projection(meta.hdr.nrow, row_idx);
  int view_ncol = 0;
  auto plan = thismatrix_disk::build_block_col_plan(meta, col_idx, view_ncol);
  const int b = Yt_acc.nrow();
  if (col_sums.size() != view_ncol || idf_full.size() != rp.view_nrow ||
      row_map.size() != rp.view_nrow || Yt_acc.ncol() != n_kept) {
    throw std::runtime_error("disk_lsi_sketch_impl: dimension mismatch");
  }

  thismatrix_disk::validate_map(row_map, n_kept);
  const int base_nr = static_cast<int>(meta.hdr.nrow);
  std::vector<int> base_rmap(base_nr, -1);
  std::vector<double> base_idf(base_nr, 0.0);
  const int* rmp = INTEGER(row_map);
  const double* idfp = REAL(idf_full);
  if (rp.identity) {
    for (int r = 0; r < base_nr; ++r) {
      base_rmap[r] = rmp[r];
      base_idf[r] = idfp[r];
    }
  } else if (!rp.has_duplicates) {
    for (int br = 0; br < base_nr; ++br) {
      const int vr = rp.single_map[br];
      if (vr >= 0) {
        base_rmap[br] = rmp[vr];
        base_idf[br] = idfp[vr];
      }
    }
  } else {
    throw std::runtime_error(
        "disk_lsi_sketch_impl: duplicate row subsets not supported for LSI");
  }

  std::vector<double> inv_csum(view_ncol, 0.0);
  const double* csum = REAL(col_sums);
  for (int c = 0; c < view_ncol; ++c) {
    if (csum[c] > 0.0 && std::isfinite(csum[c])) inv_csum[c] = 1.0 / csum[c];
  }

  const uint64_t seed64 =
      static_cast<uint64_t>(seed) * 0x9e3779b97f4a7c15ULL + 1234567ULL;
  double* ytm = REAL(Yt_acc);
  const int threads = omp_thread_count(n_threads, std::max(view_ncol, base_nr));
  thismatrix_disk::ParallelFileReader reader(
      thismatrix_disk::join_path(path, "data.bin"), threads);
  const std::size_t max_bb_cols = std::max<std::size_t>(
      static_cast<std::size_t>(threads),
      16384U / std::max<uint32_t>(1U, meta.hdr.block_cols));
  const std::size_t bb =
      std::min(std::max<std::size_t>(1, plan.size()),
               std::min(max_bb_cols,
                        static_cast<std::size_t>(std::max(1, batch_blocks))));

  std::vector<thismatrix_disk::DecodedBlockCompact> decoded(bb);
  std::vector<std::vector<uint8_t>> raw_idx_buf(
      static_cast<std::size_t>(threads)),
      raw_val_buf(static_cast<std::size_t>(threads));

  for (std::size_t p0 = 0; p0 < plan.size(); p0 += bb) {
    Rcpp::checkUserInterrupt();
    const std::size_t cnt = std::min(bb, plan.size() - p0);
    const int io_thr = omp_thread_count(n_threads, static_cast<int>(cnt));
    thismatrix_parallel::parallel_for_dynamic(
        cnt, io_thr, [&](int tid, std::size_t bi) {
          const std::size_t ut = static_cast<std::size_t>(tid);
          thismatrix_disk::decode_block_compact(
              meta, reader, plan[p0 + bi].block_id, raw_idx_buf[ut],
              raw_val_buf[ut], decoded[bi], tid, plan[p0 + bi].max_col);
        });

    std::vector<std::tuple<std::size_t, uint32_t, int>> batch_cols;
    for (std::size_t bi = 0; bi < cnt; ++bi) {
      for (const auto& pc : plan[p0 + bi].cols) {
        batch_cols.emplace_back(bi, pc.first, pc.second);
      }
    }
    const std::size_t nb_cols = batch_cols.size();
    std::vector<double> omega(nb_cols * static_cast<std::size_t>(b));
    thismatrix_parallel::parallel_for_static(
        nb_cols, threads, [&](int, std::size_t c_beg, std::size_t c_end) {
          for (std::size_t ci = c_beg; ci < c_end; ++ci) {
            const int gcell = std::get<2>(batch_cols[ci]);
            double* orow = omega.data() + ci * static_cast<std::size_t>(b);
            for (int j = 0; j < b; ++j) {
              orow[j] = thismatrix_disk::lsi_sketch_normal(seed64, gcell, j);
            }
          }
        });

    thismatrix_parallel::parallel_regions(threads, [&](int tid, int nth) {
      const uint32_t r_lo =
          static_cast<uint32_t>((static_cast<uint64_t>(tid) * base_nr) / nth);
      const uint32_t r_hi = static_cast<uint32_t>(
          (static_cast<uint64_t>(tid + 1) * base_nr) / nth);
      for (std::size_t ci = 0; ci < nb_cols; ++ci) {
        const int gcell = std::get<2>(batch_cols[ci]);
        const double inv_c = inv_csum[static_cast<std::size_t>(gcell)];
        if (method != 4 && inv_c <= 0.0) continue;
        const auto& blk = decoded[std::get<0>(batch_cols[ci])];
        const uint32_t lc = std::get<1>(batch_cols[ci]);
        const double* __restrict__ orow =
            omega.data() + ci * static_cast<std::size_t>(b);
        uint32_t kb = 0, ke = 0;
        thismatrix_disk::find_row_band_u32(blk.row_idx.data(), blk.col_ptr[lc],
                                           blk.col_ptr[lc + 1], r_lo, r_hi, kb,
                                           ke);
        for (uint32_t k = kb; k < ke; ++k) {
          const uint32_t r = blk.row_idx[k];
          const int rk = base_rmap[r];
          if (rk < 0) continue;
          const double a = thismatrix_disk::lsi_tfidf_val(
              blk.val_at(k), inv_c, base_idf[r], method, scale_factor);
          if (a == 0.0) continue;
          double* __restrict__ yrow = ytm + static_cast<std::size_t>(rk) * b;
          for (int j = 0; j < b; ++j) yrow[j] += a * orow[j];
        }
      }
    });
  }
}

// [[Rcpp::export]]
void disk_lsi_fused_aat_impl(std::string path, IntegerVector row_idx,
                             IntegerVector col_idx, NumericVector col_sums,
                             NumericVector idf_full, IntegerVector row_map,
                             int n_kept, int method, double scale_factor,
                             NumericMatrix Qt, NumericMatrix Zt_acc,
                             int batch_blocks = 16, int n_threads = 0) {
  auto meta_ptr = thismatrix_disk::get_disk_meta(path);
  const thismatrix_disk::DiskMeta& meta = *meta_ptr;
  thismatrix_disk::RowProjection rp =
      thismatrix_disk::build_row_projection(meta.hdr.nrow, row_idx);
  int view_ncol = 0;
  auto plan = thismatrix_disk::build_block_col_plan(meta, col_idx, view_ncol);
  const int b = Qt.nrow();
  if (col_sums.size() != view_ncol || idf_full.size() != rp.view_nrow ||
      row_map.size() != rp.view_nrow || Qt.ncol() != n_kept ||
      Zt_acc.nrow() != b || Zt_acc.ncol() != n_kept) {
    throw std::runtime_error("disk_lsi_fused_aat_impl: dimension mismatch");
  }

  thismatrix_disk::validate_map(row_map, n_kept);
  const int base_nr = static_cast<int>(meta.hdr.nrow);
  std::vector<int> base_rmap(static_cast<std::size_t>(base_nr), -1);
  std::vector<double> base_idf(static_cast<std::size_t>(base_nr), 0.0);
  const int* rmp = INTEGER(row_map);
  const double* idfp = REAL(idf_full);
  if (rp.identity) {
    for (int r = 0; r < base_nr; ++r) {
      base_rmap[static_cast<std::size_t>(r)] = rmp[r];
      base_idf[static_cast<std::size_t>(r)] = idfp[r];
    }
  } else if (!rp.has_duplicates) {
    for (int br = 0; br < base_nr; ++br) {
      const int vr = rp.single_map[static_cast<std::size_t>(br)];
      if (vr >= 0) {
        base_rmap[static_cast<std::size_t>(br)] = rmp[vr];
        base_idf[static_cast<std::size_t>(br)] = idfp[vr];
      }
    }
  } else {
    throw std::runtime_error(
        "disk_lsi_fused_aat_impl: duplicate row subsets not supported");
  }

  std::vector<double> inv_csum(static_cast<std::size_t>(view_ncol), 0.0);
  const double* csum = REAL(col_sums);
  for (int c = 0; c < view_ncol; ++c) {
    if (csum[c] > 0.0 && std::isfinite(csum[c]))
      inv_csum[static_cast<std::size_t>(c)] = 1.0 / csum[c];
  }

  const double* qtm = REAL(Qt);
  double* ztm = REAL(Zt_acc);
  const int threads = omp_thread_count(n_threads, std::max(view_ncol, base_nr));
  thismatrix_disk::ParallelFileReader reader(
      thismatrix_disk::join_path(path, "data.bin"), threads);
  const std::size_t max_bb_cols = std::max<std::size_t>(
      static_cast<std::size_t>(threads),
      16384U / std::max<uint32_t>(1U, meta.hdr.block_cols));
  const std::size_t bb =
      std::min(std::max<std::size_t>(1, plan.size()),
               std::min(max_bb_cols,
                        static_cast<std::size_t>(std::max(1, batch_blocks))));

  std::vector<thismatrix_disk::DecodedBlockCompact> decoded(bb);
  std::vector<std::vector<uint8_t>> raw_idx_buf(
      static_cast<std::size_t>(threads)),
      raw_val_buf(static_cast<std::size_t>(threads));

  for (std::size_t p0 = 0; p0 < plan.size(); p0 += bb) {
    Rcpp::checkUserInterrupt();
    const std::size_t cnt = std::min(bb, plan.size() - p0);
    const int io_thr = omp_thread_count(n_threads, static_cast<int>(cnt));
    thismatrix_parallel::parallel_for_dynamic(
        cnt, io_thr, [&](int tid, std::size_t bi) {
          const std::size_t ut = static_cast<std::size_t>(tid);
          thismatrix_disk::decode_block_compact(
              meta, reader, plan[p0 + bi].block_id, raw_idx_buf[ut],
              raw_val_buf[ut], decoded[bi], tid, plan[p0 + bi].max_col);
        });

    std::vector<std::tuple<std::size_t, uint32_t, int>> batch_cols;
    for (std::size_t bi = 0; bi < cnt; ++bi) {
      for (const auto& pc : plan[p0 + bi].cols)
        batch_cols.emplace_back(bi, pc.first, pc.second);
    }
    const std::size_t nb_cols = batch_cols.size();
    std::vector<double> W(nb_cols * static_cast<std::size_t>(b), 0.0);

    const std::size_t col_chunks = (nb_cols + 63) / 64;
    thismatrix_parallel::parallel_for_dynamic(
        col_chunks, threads, [&](int, std::size_t ch) {
          const std::size_t c_beg = ch * 64;
          const std::size_t c_end = std::min(nb_cols, c_beg + 64);
          for (std::size_t ci = c_beg; ci < c_end; ++ci) {
            const int gcell = std::get<2>(batch_cols[ci]);
            const double inv_c = inv_csum[static_cast<std::size_t>(gcell)];
            if (method != 4 && inv_c <= 0.0) continue;
            const auto& blk = decoded[std::get<0>(batch_cols[ci])];
            const uint32_t lc = std::get<1>(batch_cols[ci]);
            double* __restrict__ wrow =
                W.data() + ci * static_cast<std::size_t>(b);
            for (uint32_t k = blk.col_ptr[lc]; k < blk.col_ptr[lc + 1]; ++k) {
              const uint32_t r = blk.row_idx[k];
              const int rk = base_rmap[r];
              if (rk < 0) continue;
              const double a = thismatrix_disk::lsi_tfidf_val(
                  blk.val_at(k), inv_c, base_idf[r], method, scale_factor);
              if (a == 0.0) continue;
              const double* __restrict__ qrow =
                  qtm + static_cast<std::size_t>(rk) * b;
              for (int j = 0; j < b; ++j) wrow[j] += a * qrow[j];
            }
          }
        });

    thismatrix_parallel::parallel_regions(threads, [&](int tid, int nth) {
      const uint32_t r_lo =
          static_cast<uint32_t>((static_cast<uint64_t>(tid) * base_nr) / nth);
      const uint32_t r_hi = static_cast<uint32_t>(
          (static_cast<uint64_t>(tid + 1) * base_nr) / nth);
      for (std::size_t ci = 0; ci < nb_cols; ++ci) {
        const int gcell = std::get<2>(batch_cols[ci]);
        const double inv_c = inv_csum[static_cast<std::size_t>(gcell)];
        if (method != 4 && inv_c <= 0.0) continue;
        const auto& blk = decoded[std::get<0>(batch_cols[ci])];
        const uint32_t lc = std::get<1>(batch_cols[ci]);
        const double* __restrict__ wrow =
            W.data() + ci * static_cast<std::size_t>(b);
        uint32_t kb = 0, ke = 0;
        thismatrix_disk::find_row_band_u32(blk.row_idx.data(), blk.col_ptr[lc],
                                           blk.col_ptr[lc + 1], r_lo, r_hi, kb,
                                           ke);
        for (uint32_t k = kb; k < ke; ++k) {
          const uint32_t r = blk.row_idx[k];
          const int rk = base_rmap[r];
          if (rk < 0) continue;
          const double a = thismatrix_disk::lsi_tfidf_val(
              blk.val_at(k), inv_c, base_idf[r], method, scale_factor);
          if (a == 0.0) continue;
          double* __restrict__ zrow = ztm + static_cast<std::size_t>(rk) * b;
          for (int j = 0; j < b; ++j) zrow[j] += a * wrow[j];
        }
      }
    });
  }
}

// [[Rcpp::export]]
List disk_lsi_project_impl(std::string path, IntegerVector row_idx,
                           IntegerVector col_idx, NumericVector col_sums,
                           NumericVector idf_full, IntegerVector row_map,
                           int n_kept, int method, double scale_factor,
                           NumericMatrix Qt, int n_threads = 0) {
  auto meta_ptr = thismatrix_disk::get_disk_meta(path);
  const thismatrix_disk::DiskMeta& meta = *meta_ptr;
  thismatrix_disk::RowProjection rp =
      thismatrix_disk::build_row_projection(meta.hdr.nrow, row_idx);
  int view_ncol = 0;
  auto plan = thismatrix_disk::build_block_col_plan(meta, col_idx, view_ncol);
  const int b = Qt.nrow();
  if (col_sums.size() != view_ncol || idf_full.size() != rp.view_nrow ||
      row_map.size() != rp.view_nrow || Qt.ncol() != n_kept) {
    throw std::runtime_error("disk_lsi_project_impl: dimension mismatch");
  }

  thismatrix_disk::validate_map(row_map, n_kept);
  const int base_nr = static_cast<int>(meta.hdr.nrow);
  std::vector<int> base_rmap(static_cast<std::size_t>(base_nr), -1);
  std::vector<double> base_idf(static_cast<std::size_t>(base_nr), 0.0);
  const int* rmp = INTEGER(row_map);
  const double* idfp = REAL(idf_full);
  if (rp.identity) {
    for (int r = 0; r < base_nr; ++r) {
      base_rmap[static_cast<std::size_t>(r)] = rmp[r];
      base_idf[static_cast<std::size_t>(r)] = idfp[r];
    }
  } else if (!rp.has_duplicates) {
    for (int br = 0; br < base_nr; ++br) {
      const int vr = rp.single_map[static_cast<std::size_t>(br)];
      if (vr >= 0) {
        base_rmap[static_cast<std::size_t>(br)] = rmp[vr];
        base_idf[static_cast<std::size_t>(br)] = idfp[vr];
      }
    }
  } else {
    throw std::runtime_error(
        "disk_lsi_project_impl: duplicate row subsets not supported");
  }

  const double* csum = REAL(col_sums);
  const double* qtm = REAL(Qt);
  NumericMatrix Bt(b, view_ncol);
  double* btm = REAL(Bt);

  const int threads =
      omp_thread_count(n_threads, static_cast<int>(plan.size()));
  thismatrix_disk::ParallelFileReader reader(
      thismatrix_disk::join_path(path, "data.bin"), threads);
  std::vector<std::vector<uint8_t>> raw_idx_buf(
      static_cast<std::size_t>(threads));
  std::vector<std::vector<uint8_t>> raw_val_buf(
      static_cast<std::size_t>(threads));
  std::vector<thismatrix_disk::DecodedBlockCompact> blk_buf(
      static_cast<std::size_t>(threads));
  std::vector<double> thr_frob2(static_cast<std::size_t>(threads), 0.0);

  thismatrix_parallel::parallel_for_dynamic(
      plan.size(), threads, [&](int tid, std::size_t pi) {
        const auto& sel = plan[pi];
        const std::size_t ut = static_cast<std::size_t>(tid);
        auto& blk = blk_buf[ut];
        thismatrix_disk::decode_block_compact(meta, reader, sel.block_id,
                                              raw_idx_buf[ut], raw_val_buf[ut],
                                              blk, tid, sel.max_col);
        double loc_f2 = 0.0;
        for (const auto& pc : sel.cols) {
          const uint32_t lc = pc.first;
          const int gcell = pc.second;
          const double inv_c = (csum[gcell] > 0.0 && std::isfinite(csum[gcell]))
                                   ? (1.0 / csum[gcell])
                                   : 0.0;
          if (method != 4 && inv_c <= 0.0) continue;
          double col_f2 = 0.0;
          double* __restrict__ brow = btm + static_cast<std::size_t>(gcell) * b;
          for (uint32_t k = blk.col_ptr[lc]; k < blk.col_ptr[lc + 1]; ++k) {
            const uint32_t r = blk.row_idx[k];
            const int rk = base_rmap[r];
            if (rk < 0) continue;
            const double a = thismatrix_disk::lsi_tfidf_val(
                blk.val_at(k), inv_c, base_idf[r], method, scale_factor);
            if (a == 0.0) continue;
            col_f2 += a * a;
            const double* __restrict__ qrow =
                qtm + static_cast<std::size_t>(rk) * b;
            for (int j = 0; j < b; ++j) brow[j] += a * qrow[j];
          }
          loc_f2 += col_f2;
        }
        thr_frob2[ut] += loc_f2;
      });

  double frob2 = 0.0;
  for (double v : thr_frob2) frob2 += v;
  return List::create(Named("Bt") = Bt, Named("frob2") = frob2);
}

// [[Rcpp::export]]
void disk_lsi_rmul_impl(std::string path, IntegerVector row_idx,
                        IntegerVector col_idx, NumericVector col_sums,
                        NumericVector idf_full, IntegerVector row_map,
                        int n_kept, int method, double scale_factor,
                        NumericMatrix Vt, NumericMatrix Yt_acc,
                        int batch_blocks = 16, int n_threads = 0) {
  auto meta_ptr = thismatrix_disk::get_disk_meta(path);
  const thismatrix_disk::DiskMeta& meta = *meta_ptr;
  thismatrix_disk::RowProjection rp =
      thismatrix_disk::build_row_projection(meta.hdr.nrow, row_idx);
  int view_ncol = 0;
  auto plan = thismatrix_disk::build_block_col_plan(meta, col_idx, view_ncol);
  const int b = Vt.nrow();
  if (col_sums.size() != view_ncol || idf_full.size() != rp.view_nrow ||
      row_map.size() != rp.view_nrow || Vt.ncol() != view_ncol ||
      Yt_acc.nrow() != b || Yt_acc.ncol() != n_kept) {
    throw std::runtime_error("disk_lsi_rmul_impl: dimension mismatch");
  }

  thismatrix_disk::validate_map(row_map, n_kept);
  const int base_nr = static_cast<int>(meta.hdr.nrow);
  std::vector<int> base_rmap(static_cast<std::size_t>(base_nr), -1);
  std::vector<double> base_idf(static_cast<std::size_t>(base_nr), 0.0);
  const int* rmp = INTEGER(row_map);
  const double* idfp = REAL(idf_full);
  if (rp.identity) {
    for (int r = 0; r < base_nr; ++r) {
      base_rmap[static_cast<std::size_t>(r)] = rmp[r];
      base_idf[static_cast<std::size_t>(r)] = idfp[r];
    }
  } else if (!rp.has_duplicates) {
    for (int br = 0; br < base_nr; ++br) {
      const int vr = rp.single_map[static_cast<std::size_t>(br)];
      if (vr >= 0) {
        base_rmap[static_cast<std::size_t>(br)] = rmp[vr];
        base_idf[static_cast<std::size_t>(br)] = idfp[vr];
      }
    }
  } else {
    throw std::runtime_error(
        "disk_lsi_rmul_impl: duplicate row subsets not supported");
  }

  std::vector<double> inv_csum(static_cast<std::size_t>(view_ncol), 0.0);
  const double* csum = REAL(col_sums);
  for (int c = 0; c < view_ncol; ++c) {
    if (csum[c] > 0.0 && std::isfinite(csum[c]))
      inv_csum[static_cast<std::size_t>(c)] = 1.0 / csum[c];
  }

  const double* vtm = REAL(Vt);
  double* ytm = REAL(Yt_acc);
  const int threads = omp_thread_count(n_threads, std::max(view_ncol, base_nr));
  thismatrix_disk::ParallelFileReader reader(
      thismatrix_disk::join_path(path, "data.bin"), threads);
  const std::size_t max_bb_cols = std::max<std::size_t>(
      static_cast<std::size_t>(threads),
      16384U / std::max<uint32_t>(1U, meta.hdr.block_cols));
  const std::size_t bb =
      std::min(std::max<std::size_t>(1, plan.size()),
               std::min(max_bb_cols,
                        static_cast<std::size_t>(std::max(1, batch_blocks))));

  std::vector<thismatrix_disk::DecodedBlockCompact> decoded(bb);
  std::vector<std::vector<uint8_t>> raw_idx_buf(
      static_cast<std::size_t>(threads)),
      raw_val_buf(static_cast<std::size_t>(threads));

  for (std::size_t p0 = 0; p0 < plan.size(); p0 += bb) {
    Rcpp::checkUserInterrupt();
    const std::size_t cnt = std::min(bb, plan.size() - p0);
    const int io_thr = omp_thread_count(n_threads, static_cast<int>(cnt));
    thismatrix_parallel::parallel_for_dynamic(
        cnt, io_thr, [&](int tid, std::size_t bi) {
          const std::size_t ut = static_cast<std::size_t>(tid);
          thismatrix_disk::decode_block_compact(
              meta, reader, plan[p0 + bi].block_id, raw_idx_buf[ut],
              raw_val_buf[ut], decoded[bi], tid, plan[p0 + bi].max_col);
        });

    std::vector<std::tuple<std::size_t, uint32_t, int>> batch_cols;
    for (std::size_t bi = 0; bi < cnt; ++bi) {
      for (const auto& pc : plan[p0 + bi].cols)
        batch_cols.emplace_back(bi, pc.first, pc.second);
    }
    const std::size_t nb_cols = batch_cols.size();

    thismatrix_parallel::parallel_regions(threads, [&](int tid, int nth) {
      const uint32_t r_lo =
          static_cast<uint32_t>((static_cast<uint64_t>(tid) * base_nr) / nth);
      const uint32_t r_hi = static_cast<uint32_t>(
          (static_cast<uint64_t>(tid + 1) * base_nr) / nth);
      for (std::size_t ci = 0; ci < nb_cols; ++ci) {
        const int gcell = std::get<2>(batch_cols[ci]);
        const double inv_c = inv_csum[static_cast<std::size_t>(gcell)];
        if (method != 4 && inv_c <= 0.0) continue;
        const auto& blk = decoded[std::get<0>(batch_cols[ci])];
        const uint32_t lc = std::get<1>(batch_cols[ci]);
        const double* __restrict__ vrow =
            vtm + static_cast<std::size_t>(gcell) * b;
        uint32_t kb = 0, ke = 0;
        thismatrix_disk::find_row_band_u32(blk.row_idx.data(), blk.col_ptr[lc],
                                           blk.col_ptr[lc + 1], r_lo, r_hi, kb,
                                           ke);
        for (uint32_t k = kb; k < ke; ++k) {
          const uint32_t r = blk.row_idx[k];
          const int rk = base_rmap[r];
          if (rk < 0) continue;
          const double a = thismatrix_disk::lsi_tfidf_val(
              blk.val_at(k), inv_c, base_idf[r], method, scale_factor);
          if (a == 0.0) continue;
          double* __restrict__ yrow = ytm + static_cast<std::size_t>(rk) * b;
          for (int j = 0; j < b; ++j) yrow[j] += a * vrow[j];
        }
      }
    });
  }
}

namespace thismatrix_lsi_cache {

constexpr char kLsiCscMagic[8] = {'T', 'M', 'L', 'S', 'C', 'S', 'C', '2'};

struct LsiCscBandHeader {
  char magic[8];
  uint32_t n_peaks;
  uint32_t n_cells;
  uint64_t nnz;
  uint64_t n_nonempty_cols;
  uint64_t offs_offset;
};
static_assert(sizeof(LsiCscBandHeader) == 40,
              "LsiCscBandHeader must be 40 bytes");

struct BandWriter {
  std::string path;
  thismatrix_disk::File fp{nullptr, &std::fclose};
  std::vector<uint8_t> buf;
  std::vector<uint64_t> col_offs;
  uint64_t payload_written = 0;
  uint64_t nnz = 0;
  uint64_t n_nonempty_cols = 0;

  void open(const std::string& p) {
    path = p;
    std::FILE* raw = std::fopen(path.c_str(), "wb");
    if (!raw)
      throw std::runtime_error("DiskMatrix LSI cache: failed to create " +
                               path);
    fp.reset(raw);
    LsiCscBandHeader placeholder{};
    thismatrix_disk::write_exact(fp.get(), &placeholder, sizeof(placeholder),
                                 "lsi_cache(hdr0)");
    buf.clear();
    buf.reserve(262144);
    col_offs.clear();
    payload_written = 0;
    nnz = 0;
    n_nonempty_cols = 0;
  }

  void flush() {
    if (!buf.empty()) {
      thismatrix_disk::write_exact(fp.get(), buf.data(), buf.size(),
                                   "lsi_cache(data)");
      buf.clear();
    }
  }

  inline void append_col(uint32_t out_c, const uint16_t* rows,
                         const double* vals, uint32_t cnt) {
    if (cnt == 0) return;
    const uint32_t pad_u16 = (4U - (cnt & 3U)) & 3U;
    const std::size_t rec_bytes =
        8U + static_cast<std::size_t>(cnt) * sizeof(double) +
        static_cast<std::size_t>(cnt + pad_u16) * sizeof(uint16_t);
    col_offs.push_back(payload_written);
    payload_written += static_cast<uint64_t>(rec_bytes);
    if (buf.size() + rec_bytes > 262144U && !buf.empty()) flush();
    const std::size_t pos = buf.size();
    buf.resize(pos + rec_bytes);
    uint8_t* dst = buf.data() + pos;
    uint32_t hdr[2] = {out_c, cnt};
    std::memcpy(dst, hdr, 8U);
    dst += 8U;
    std::memcpy(dst, vals, static_cast<std::size_t>(cnt) * sizeof(double));
    dst += static_cast<std::size_t>(cnt) * sizeof(double);
    std::memcpy(dst, rows, static_cast<std::size_t>(cnt) * sizeof(uint16_t));
    if (pad_u16 > 0) {
      std::memset(dst + static_cast<std::size_t>(cnt) * sizeof(uint16_t), 0,
                  static_cast<std::size_t>(pad_u16) * sizeof(uint16_t));
    }
    nnz += static_cast<uint64_t>(cnt);
    ++n_nonempty_cols;
  }

  std::string finalize(uint32_t n_peaks, uint32_t n_cells) {
    flush();
    if (nnz == 0) {
      fp.reset();
      std::remove(path.c_str());
      return std::string();
    }
    const uint64_t offs_offset =
        static_cast<uint64_t>(sizeof(LsiCscBandHeader)) + payload_written;
    if (!col_offs.empty()) {
      thismatrix_disk::write_exact(fp.get(), col_offs.data(),
                                   col_offs.size() * sizeof(uint64_t),
                                   "lsi_cache(offs)");
    }
    if (!thismatrix_disk::file_seek64(fp.get(), 0, SEEK_SET)) {
      throw std::runtime_error("DiskMatrix LSI cache: fseek failed on " + path);
    }
    LsiCscBandHeader hdr{};
    std::memcpy(hdr.magic, kLsiCscMagic, 8);
    hdr.n_peaks = n_peaks;
    hdr.n_cells = n_cells;
    hdr.nnz = nnz;
    hdr.n_nonempty_cols = n_nonempty_cols;
    hdr.offs_offset = offs_offset;
    thismatrix_disk::write_exact(fp.get(), &hdr, sizeof(hdr), "lsi_cache(hdr)");
    thismatrix_disk::close_output(fp.release());
    return path;
  }
};

#ifndef _WIN32
class MappedReadOnlyFile {
 public:
  explicit MappedReadOnlyFile(const std::string& path) {
    fd_ = ::open(path.c_str(), O_RDONLY);
    if (fd_ < 0)
      throw std::runtime_error("disk_lsi_cache_aat_impl: failed to open " +
                               path);
    struct stat st{};
    if (::fstat(fd_, &st) != 0) {
      ::close(fd_);
      fd_ = -1;
      throw std::runtime_error("disk_lsi_cache_aat_impl: fstat failed on " +
                               path);
    }
    size_ = static_cast<std::size_t>(st.st_size);
    if (size_ > 0) {
      void* p = ::mmap(nullptr, size_, PROT_READ, MAP_PRIVATE, fd_, 0);
      if (p == MAP_FAILED) {
        ::close(fd_);
        fd_ = -1;
        throw std::runtime_error("disk_lsi_cache_aat_impl: mmap failed on " +
                                 path);
      }
      data_ = static_cast<const uint8_t*>(p);
#ifdef MADV_SEQUENTIAL
      ::madvise(p, size_, MADV_SEQUENTIAL);
#endif
    }
  }

  ~MappedReadOnlyFile() {
    if (data_ != nullptr && size_ > 0) {
      ::munmap(const_cast<uint8_t*>(data_), size_);
    }
    if (fd_ >= 0) ::close(fd_);
  }

  MappedReadOnlyFile(const MappedReadOnlyFile&) = delete;
  MappedReadOnlyFile& operator=(const MappedReadOnlyFile&) = delete;

  const uint8_t* data() const { return data_; }
  std::size_t size() const { return size_; }

 private:
  int fd_ = -1;
  const uint8_t* data_ = nullptr;
  std::size_t size_ = 0;
};
#endif

inline void build_band_ranges(int n_kept, std::vector<int>& band_lo,
                              std::vector<int>& band_hi,
                              std::vector<uint16_t>& kept_to_band) {
  band_lo.clear();
  band_hi.clear();
  kept_to_band.assign(static_cast<std::size_t>(n_kept), 0);
  if (n_kept <= 0) return;

  constexpr int kTargetPeaks = 16384;
  constexpr int kMaxPeaksU16 = 65535;
  int n_bands = std::max(1, (n_kept + kTargetPeaks - 1) / kTargetPeaks);
  if (n_bands > 64) {
    const int min_u16_bands = (n_kept + kMaxPeaksU16 - 1) / kMaxPeaksU16;
    n_bands = std::max(64, min_u16_bands);
  }
  n_bands = std::min(n_bands, n_kept);

  for (int b = 0; b < n_bands; ++b) {
    const int lo =
        static_cast<int>((static_cast<int64_t>(b) * n_kept) / n_bands);
    const int hi =
        static_cast<int>((static_cast<int64_t>(b + 1) * n_kept) / n_bands);
    if (lo < hi) {
      band_lo.push_back(lo);
      band_hi.push_back(hi);
    }
  }
  for (std::size_t b = 0; b < band_lo.size(); ++b) {
    for (int rk = band_lo[b]; rk < band_hi[b]; ++rk) {
      kept_to_band[static_cast<std::size_t>(rk)] = static_cast<uint16_t>(b);
    }
  }
}

}

// [[Rcpp::export]]
CharacterVector disk_lsi_cache_build_impl(
    std::string path, IntegerVector row_idx, IntegerVector col_idx,
    NumericVector col_sums, NumericVector idf_full, IntegerVector row_map,
    int n_kept, int method, double scale_factor, std::string cache_dir,
    NumericVector row_nnz_kept, int n_threads = 0) {
  (void)row_nnz_kept;
  auto meta_ptr = thismatrix_disk::get_disk_meta(path);
  const thismatrix_disk::DiskMeta& meta = *meta_ptr;
  thismatrix_disk::RowProjection rp =
      thismatrix_disk::build_row_projection(meta.hdr.nrow, row_idx);
  int view_ncol = 0;
  auto plan = thismatrix_disk::build_block_col_plan(meta, col_idx, view_ncol);
  if (col_sums.size() != view_ncol || idf_full.size() != rp.view_nrow ||
      row_map.size() != rp.view_nrow) {
    throw std::runtime_error("disk_lsi_cache_build_impl: dimension mismatch");
  }
  thismatrix_disk::validate_map(row_map, n_kept);
  if (n_kept == 0 || view_ncol == 0 || plan.empty()) {
    return CharacterVector(0);
  }
  thismatrix_disk::ensure_dir(cache_dir);

  const int base_nr = static_cast<int>(meta.hdr.nrow);
  std::vector<int> base_rmap(static_cast<std::size_t>(base_nr), -1);
  std::vector<double> base_idf(static_cast<std::size_t>(base_nr), 0.0);
  const int* rmp = INTEGER(row_map);
  const double* idfp = REAL(idf_full);
  if (rp.identity) {
    for (int r = 0; r < base_nr; ++r) {
      base_rmap[static_cast<std::size_t>(r)] = rmp[r];
      base_idf[static_cast<std::size_t>(r)] = idfp[r];
    }
  } else if (!rp.has_duplicates) {
    for (int br = 0; br < base_nr; ++br) {
      const int vr = rp.single_map[static_cast<std::size_t>(br)];
      if (vr >= 0) {
        base_rmap[static_cast<std::size_t>(br)] = rmp[vr];
        base_idf[static_cast<std::size_t>(br)] = idfp[vr];
      }
    }
  } else {
    throw std::runtime_error(
        "disk_lsi_cache_build_impl: duplicate row subsets not supported");
  }

  bool is_mono = true;
  int prev_rk = -1;
  std::vector<uint32_t> kept_to_base(static_cast<std::size_t>(n_kept), 0);
  for (int br = 0; br < base_nr; ++br) {
    const int rk = base_rmap[static_cast<std::size_t>(br)];
    if (rk >= 0) {
      if (rk <= prev_rk) is_mono = false;
      prev_rk = rk;
      kept_to_base[static_cast<std::size_t>(rk)] = static_cast<uint32_t>(br);
    }
  }

  std::vector<int> band_lo, band_hi;
  std::vector<uint16_t> kept_to_band;
  thismatrix_lsi_cache::build_band_ranges(n_kept, band_lo, band_hi,
                                          kept_to_band);
  const std::size_t n_bands = band_lo.size();

  std::vector<uint32_t> band_base_lo(n_bands, 0),
      band_base_hi(n_bands, static_cast<uint32_t>(base_nr));
  if (is_mono) {
    for (std::size_t b = 0; b < n_bands; ++b) {
      band_base_lo[b] = kept_to_base[static_cast<std::size_t>(band_lo[b])];
      band_base_hi[b] =
          kept_to_base[static_cast<std::size_t>(band_hi[b] - 1)] + 1U;
    }
  }

  std::vector<double> inv_csum(static_cast<std::size_t>(view_ncol), 0.0);
  const double* csum = REAL(col_sums);
  for (int c = 0; c < view_ncol; ++c) {
    if (csum[c] > 0.0 && std::isfinite(csum[c]))
      inv_csum[static_cast<std::size_t>(c)] = 1.0 / csum[c];
  }

  const int threads = omp_thread_count(
      n_threads,
      std::max<int>(static_cast<int>(n_bands), static_cast<int>(plan.size())));
  thismatrix_disk::ParallelFileReader reader(
      thismatrix_disk::join_path(path, "data.bin"), threads);

  std::vector<thismatrix_lsi_cache::BandWriter> writers(n_bands);
  for (std::size_t b = 0; b < n_bands; ++b) {
    writers[b].open(thismatrix_disk::join_path(
        cache_dir, "csc_band_" + std::to_string(b) + ".bin"));
  }

  const uint32_t bc_est = std::max<uint32_t>(1, meta.hdr.block_cols);
  const std::size_t bb = std::max<std::size_t>(
      1, std::min<std::size_t>(
             plan.size(),
             std::min<std::size_t>(static_cast<std::size_t>(threads),
                                   std::max<std::size_t>(2, 8192U / bc_est))));
  std::vector<thismatrix_disk::DecodedBlockCompact> decoded(bb);
  std::vector<std::vector<uint8_t>> raw_idx_buf(
      static_cast<std::size_t>(threads));
  std::vector<std::vector<uint8_t>> raw_val_buf(
      static_cast<std::size_t>(threads));

  std::vector<std::vector<uint16_t>> col_r_buf(
      static_cast<std::size_t>(threads));
  std::vector<std::vector<double>> col_v_buf(static_cast<std::size_t>(threads));

  for (std::size_t p0 = 0; p0 < plan.size(); p0 += bb) {
    Rcpp::checkUserInterrupt();
    const std::size_t cnt = std::min(bb, plan.size() - p0);
    const int io_thr = omp_thread_count(n_threads, static_cast<int>(cnt));
    thismatrix_parallel::parallel_for_dynamic(
        cnt, io_thr, [&](int tid, std::size_t bi) {
          const std::size_t ut = static_cast<std::size_t>(tid);
          thismatrix_disk::decode_block_compact(
              meta, reader, plan[p0 + bi].block_id, raw_idx_buf[ut],
              raw_val_buf[ut], decoded[bi], tid, plan[p0 + bi].max_col);
        });

    std::vector<std::tuple<std::size_t, uint32_t, int>> batch_cols;
    for (std::size_t bi = 0; bi < cnt; ++bi) {
      for (const auto& pc : plan[p0 + bi].cols)
        batch_cols.emplace_back(bi, pc.first, pc.second);
    }
    const std::size_t nb_cols = batch_cols.size();

    if (is_mono) {
      const int b_thr = omp_thread_count(n_threads, static_cast<int>(n_bands));
      thismatrix_parallel::parallel_for_dynamic(
          n_bands, b_thr, [&](int tid, std::size_t b) {
            const uint32_t r_lo = band_base_lo[b];
            const uint32_t r_hi = band_base_hi[b];
            const int k_lo = band_lo[b];
            auto& cr = col_r_buf[static_cast<std::size_t>(tid)];
            auto& cv = col_v_buf[static_cast<std::size_t>(tid)];
            auto& wr = writers[b];
            for (std::size_t ci = 0; ci < nb_cols; ++ci) {
              const int gcell = std::get<2>(batch_cols[ci]);
              const double inv_c = inv_csum[static_cast<std::size_t>(gcell)];
              if (method != 4 && inv_c <= 0.0) continue;
              const auto& blk = decoded[std::get<0>(batch_cols[ci])];
              const uint32_t lc = std::get<1>(batch_cols[ci]);
              uint32_t kb = 0, ke = 0;
              thismatrix_disk::find_row_band_u32(
                  blk.row_idx.data(), blk.col_ptr[lc], blk.col_ptr[lc + 1],
                  r_lo, r_hi, kb, ke);
              if (kb == ke) continue;
              cr.clear();
              cv.clear();
              for (uint32_t k = kb; k < ke; ++k) {
                const uint32_t r = blk.row_idx[k];
                const int rk = base_rmap[r];
                if (rk < 0) continue;
                const double a = thismatrix_disk::lsi_tfidf_val(
                    blk.val_at(k), inv_c, base_idf[r], method, scale_factor);
                if (a == 0.0) continue;
                cr.push_back(static_cast<uint16_t>(rk - k_lo));
                cv.push_back(a);
              }
              if (!cr.empty()) {
                wr.append_col(static_cast<uint32_t>(gcell), cr.data(),
                              cv.data(), static_cast<uint32_t>(cr.size()));
              }
            }
          });
    } else {
      const int b_thr = omp_thread_count(n_threads, static_cast<int>(n_bands));
      std::vector<std::vector<std::pair<uint16_t, double>>> thr_pairs(
          static_cast<std::size_t>(b_thr));
      thismatrix_parallel::parallel_for_dynamic(
          n_bands, b_thr, [&](int tid, std::size_t b) {
            const int k_lo = band_lo[b];
            const int k_hi = band_hi[b];
            auto& pairs = thr_pairs[static_cast<std::size_t>(tid)];
            auto& cr = col_r_buf[static_cast<std::size_t>(tid)];
            auto& cv = col_v_buf[static_cast<std::size_t>(tid)];
            auto& wr = writers[b];
            for (std::size_t ci = 0; ci < nb_cols; ++ci) {
              const int gcell = std::get<2>(batch_cols[ci]);
              const double inv_c = inv_csum[static_cast<std::size_t>(gcell)];
              if (method != 4 && inv_c <= 0.0) continue;
              const auto& blk = decoded[std::get<0>(batch_cols[ci])];
              const uint32_t lc = std::get<1>(batch_cols[ci]);
              pairs.clear();
              for (uint32_t k = blk.col_ptr[lc]; k < blk.col_ptr[lc + 1]; ++k) {
                const uint32_t r = blk.row_idx[k];
                const int rk = base_rmap[r];
                if (rk < k_lo || rk >= k_hi) continue;
                const double a = thismatrix_disk::lsi_tfidf_val(
                    blk.val_at(k), inv_c, base_idf[r], method, scale_factor);
                if (a == 0.0) continue;
                pairs.emplace_back(static_cast<uint16_t>(rk - k_lo), a);
              }
              if (!pairs.empty()) {
                std::sort(pairs.begin(), pairs.end(),
                          [](const std::pair<uint16_t, double>& u,
                             const std::pair<uint16_t, double>& v) {
                            return u.first < v.first;
                          });
                cr.resize(pairs.size());
                cv.resize(pairs.size());
                for (std::size_t q = 0; q < pairs.size(); ++q) {
                  cr[q] = pairs[q].first;
                  cv[q] = pairs[q].second;
                }
                wr.append_col(static_cast<uint32_t>(gcell), cr.data(),
                              cv.data(), static_cast<uint32_t>(cr.size()));
              }
            }
          });
    }
  }

  std::vector<std::string> out_files;
  out_files.reserve(n_bands);
  for (std::size_t b = 0; b < n_bands; ++b) {
    std::string f =
        writers[b].finalize(static_cast<uint32_t>(band_hi[b] - band_lo[b]),
                            static_cast<uint32_t>(view_ncol));
    if (!f.empty()) out_files.push_back(std::move(f));
  }

  CharacterVector res(static_cast<R_xlen_t>(out_files.size()));
  for (std::size_t k = 0; k < out_files.size(); ++k)
    res[static_cast<R_xlen_t>(k)] = out_files[k];
  return res;
}

// [[Rcpp::export]]
CharacterVector dgc_lsi_cache_build_impl(
    IntegerVector p, IntegerVector i, NumericVector x, int nrow, int ncol,
    NumericVector col_sums, NumericVector idf_full, IntegerVector row_map,
    int n_kept, int method, double scale_factor, std::string cache_dir,
    NumericVector row_nnz_kept, int n_threads = 0) {
  (void)row_nnz_kept;
  thismatrix_disk::validate_csc(p, i, x, nrow, ncol);
  if (col_sums.size() != ncol || idf_full.size() != nrow ||
      row_map.size() != nrow) {
    throw std::runtime_error("dgc_lsi_cache_build_impl: dimension mismatch");
  }
  thismatrix_disk::validate_map(row_map, n_kept);
  if (n_kept == 0 || ncol == 0) return CharacterVector(0);
  thismatrix_disk::ensure_dir(cache_dir);

  const int* pp = INTEGER(p);
  const int* ip = INTEGER(i);
  const double* xp = REAL(x);
  const int* rmp = INTEGER(row_map);
  const double* idfp = REAL(idf_full);
  const double* csum = REAL(col_sums);

  std::vector<double> inv_csum(static_cast<std::size_t>(ncol), 0.0);
  for (int c = 0; c < ncol; ++c) {
    if (csum[c] > 0.0 && std::isfinite(csum[c]))
      inv_csum[static_cast<std::size_t>(c)] = 1.0 / csum[c];
  }

  bool is_mono = true;
  int prev_rk = -1;
  std::vector<int> kept_to_base(static_cast<std::size_t>(n_kept), 0);
  for (int r = 0; r < nrow; ++r) {
    const int rk = rmp[r];
    if (rk >= 0) {
      if (rk <= prev_rk) is_mono = false;
      prev_rk = rk;
      kept_to_base[static_cast<std::size_t>(rk)] = r;
    }
  }

  std::vector<int> band_lo, band_hi;
  std::vector<uint16_t> kept_to_band;
  thismatrix_lsi_cache::build_band_ranges(n_kept, band_lo, band_hi,
                                          kept_to_band);
  const std::size_t n_bands = band_lo.size();

  const int threads = omp_thread_count(n_threads, static_cast<int>(n_bands));
  std::vector<std::string> band_files(n_bands);

  thismatrix_parallel::parallel_for_dynamic(
      n_bands, threads, [&](int, std::size_t b) {
        const int k_lo = band_lo[b];
        const int k_hi = band_hi[b];
        const uint32_t n_peaks = static_cast<uint32_t>(k_hi - k_lo);
        const int r_lo =
            is_mono ? kept_to_base[static_cast<std::size_t>(k_lo)] : 0;
        const int r_hi =
            is_mono ? (kept_to_base[static_cast<std::size_t>(k_hi - 1)] + 1)
                    : nrow;

        thismatrix_lsi_cache::BandWriter wr;
        wr.open(thismatrix_disk::join_path(
            cache_dir, "csc_band_" + std::to_string(b) + ".bin"));
        std::vector<uint16_t> cr;
        std::vector<double> cv;
        std::vector<std::pair<uint16_t, double>> pairs;

        for (int c = 0; c < ncol; ++c) {
          const double inv_c = inv_csum[static_cast<std::size_t>(c)];
          if (method != 4 && inv_c <= 0.0) continue;
          int kb = pp[c], ke = pp[c + 1];
          if (is_mono) {
            const int* beg_p = std::lower_bound(ip + kb, ip + ke, r_lo);
            const int* end_p = std::lower_bound(beg_p, ip + ke, r_hi);
            kb = static_cast<int>(beg_p - ip);
            ke = static_cast<int>(end_p - ip);
            if (kb == ke) continue;
            cr.clear();
            cv.clear();
            for (int k = kb; k < ke; ++k) {
              const int r = ip[k];
              const int rk = rmp[r];
              if (rk < k_lo || rk >= k_hi) continue;
              const double a = thismatrix_disk::lsi_tfidf_val(
                  xp[k], inv_c, idfp[r], method, scale_factor);
              if (a == 0.0) continue;
              cr.push_back(static_cast<uint16_t>(rk - k_lo));
              cv.push_back(a);
            }
            if (!cr.empty()) {
              wr.append_col(static_cast<uint32_t>(c), cr.data(), cv.data(),
                            static_cast<uint32_t>(cr.size()));
            }
          } else {
            pairs.clear();
            for (int k = kb; k < ke; ++k) {
              const int r = ip[k];
              const int rk = rmp[r];
              if (rk < k_lo || rk >= k_hi) continue;
              const double a = thismatrix_disk::lsi_tfidf_val(
                  xp[k], inv_c, idfp[r], method, scale_factor);
              if (a == 0.0) continue;
              pairs.emplace_back(static_cast<uint16_t>(rk - k_lo), a);
            }
            if (!pairs.empty()) {
              std::sort(pairs.begin(), pairs.end(),
                        [](const std::pair<uint16_t, double>& u,
                           const std::pair<uint16_t, double>& v) {
                          return u.first < v.first;
                        });
              cr.resize(pairs.size());
              cv.resize(pairs.size());
              for (std::size_t q = 0; q < pairs.size(); ++q) {
                cr[q] = pairs[q].first;
                cv[q] = pairs[q].second;
              }
              wr.append_col(static_cast<uint32_t>(c), cr.data(), cv.data(),
                            static_cast<uint32_t>(cr.size()));
            }
          }
        }
        band_files[b] = wr.finalize(n_peaks, static_cast<uint32_t>(ncol));
      });

  std::vector<std::string> kept_files;
  for (const auto& f : band_files) {
    if (!f.empty()) kept_files.push_back(f);
  }
  CharacterVector res(static_cast<R_xlen_t>(kept_files.size()));
  for (std::size_t k = 0; k < kept_files.size(); ++k)
    res[static_cast<R_xlen_t>(k)] = kept_files[k];
  return res;
}

// [[Rcpp::export]]
NumericMatrix disk_lsi_cache_aat_impl(CharacterVector band_files, int n_cells,
                                      NumericMatrix Qt, int n_threads = 0) {
  const int b = Qt.nrow();
  if (n_cells < 1 || b < 1 || Qt.ncol() != n_cells) {
    throw std::runtime_error("disk_lsi_cache_aat_impl: dimension mismatch");
  }
  NumericMatrix Zt(b, n_cells);
  if (band_files.size() == 0) return Zt;

  const double* qtm = REAL(Qt);
  double* ztm = REAL(Zt);
  const int threads = omp_thread_count(n_threads, n_cells);

  std::vector<double> W_band;
  std::vector<std::vector<double>> thr_zacc(
      static_cast<std::size_t>(threads),
      std::vector<double>(static_cast<std::size_t>(b)));
#ifdef _WIN32
  std::vector<uint64_t> raw_u64;
#endif

  for (R_xlen_t fi = 0; fi < band_files.size(); ++fi) {
    Rcpp::checkUserInterrupt();
    const std::string fpath = as<std::string>(band_files[fi]);
    thismatrix_lsi_cache::LsiCscBandHeader hdr{};
    const uint8_t* base = nullptr;
    const uint64_t* offs_p = nullptr;
    std::size_t payload_bytes = 0;

#ifndef _WIN32
    thismatrix_lsi_cache::MappedReadOnlyFile mapped(fpath);
    if (mapped.size() < sizeof(hdr)) {
      throw std::runtime_error("disk_lsi_cache_aat_impl: truncated band file " +
                               fpath);
    }
    std::memcpy(&hdr, mapped.data(), sizeof(hdr));
    if (std::memcmp(hdr.magic, thismatrix_lsi_cache::kLsiCscMagic, 8) != 0) {
      throw std::runtime_error(
          "disk_lsi_cache_aat_impl: invalid band magic in " + fpath);
    }
    if (hdr.n_cells != static_cast<uint32_t>(n_cells)) {
      throw std::runtime_error("disk_lsi_cache_aat_impl: n_cells mismatch in " +
                               fpath);
    }
    if (hdr.nnz == 0 || hdr.n_peaks == 0 || hdr.n_nonempty_cols == 0) continue;
    if (hdr.offs_offset < sizeof(hdr) || hdr.offs_offset > mapped.size() ||
        (hdr.offs_offset & 7U) != 0U ||
        hdr.n_nonempty_cols >
            (mapped.size() - hdr.offs_offset) / sizeof(uint64_t) ||
        hdr.offs_offset + hdr.n_nonempty_cols * sizeof(uint64_t) !=
            mapped.size()) {
      throw std::runtime_error(
          "disk_lsi_cache_aat_impl: corrupt column payload in " + fpath);
    }
    payload_bytes = static_cast<std::size_t>(hdr.offs_offset - sizeof(hdr));
    base = mapped.data() + sizeof(hdr);
    offs_p = reinterpret_cast<const uint64_t*>(mapped.data() + hdr.offs_offset);
#else
    {
      thismatrix_disk::File fp(std::fopen(fpath.c_str(), "rb"), &std::fclose);
      if (!fp)
        throw std::runtime_error("disk_lsi_cache_aat_impl: failed to open " +
                                 fpath);
      if (!thismatrix_disk::file_seek64(fp.get(), 0, SEEK_END)) {
        throw std::runtime_error("disk_lsi_cache_aat_impl: fseek failed on " +
                                 fpath);
      }
      const int64_t fsz = thismatrix_disk::file_tell64(fp.get());
      if (fsz < static_cast<int64_t>(sizeof(hdr))) {
        throw std::runtime_error(
            "disk_lsi_cache_aat_impl: truncated band file " + fpath);
      }
      if (!thismatrix_disk::file_seek64(fp.get(), 0, SEEK_SET)) {
        throw std::runtime_error(
            "disk_lsi_cache_aat_impl: fseek(0) failed on " + fpath);
      }
      thismatrix_disk::read_exact(fp.get(), &hdr, sizeof(hdr),
                                  "lsi_cache(hdr)");
      if (std::memcmp(hdr.magic, thismatrix_lsi_cache::kLsiCscMagic, 8) != 0) {
        throw std::runtime_error(
            "disk_lsi_cache_aat_impl: invalid band magic in " + fpath);
      }
      if (hdr.n_cells != static_cast<uint32_t>(n_cells)) {
        throw std::runtime_error(
            "disk_lsi_cache_aat_impl: n_cells mismatch in " + fpath);
      }
      if (hdr.nnz == 0 || hdr.n_peaks == 0 || hdr.n_nonempty_cols == 0)
        continue;
      const uint64_t fsz_u64 = static_cast<uint64_t>(fsz);
      if (hdr.offs_offset < sizeof(hdr) || hdr.offs_offset > fsz_u64 ||
          (hdr.offs_offset & 7U) != 0U ||
          hdr.n_nonempty_cols >
              (fsz_u64 - hdr.offs_offset) / sizeof(uint64_t) ||
          hdr.offs_offset + hdr.n_nonempty_cols * sizeof(uint64_t) != fsz_u64) {
        throw std::runtime_error(
            "disk_lsi_cache_aat_impl: corrupt column payload in " + fpath);
      }
      const uint64_t body_u64 = fsz_u64 - sizeof(hdr);
      if (body_u64 > std::numeric_limits<std::size_t>::max()) {
        throw std::runtime_error(
            "disk_lsi_cache_aat_impl: band file exceeds address space in " +
            fpath);
      }
      const std::size_t body_bytes = static_cast<std::size_t>(body_u64);
      raw_u64.resize((body_bytes + 7U) / 8U);
      if (body_bytes > 0) {
        thismatrix_disk::read_exact(fp.get(), raw_u64.data(), body_bytes,
                                    "lsi_cache(payload)");
      }
      payload_bytes = static_cast<std::size_t>(hdr.offs_offset - sizeof(hdr));
      base = reinterpret_cast<const uint8_t*>(raw_u64.data());
      offs_p = reinterpret_cast<const uint64_t*>(base + payload_bytes);
    }
#endif

    if (hdr.n_peaks > 65535U ||
        hdr.n_nonempty_cols > static_cast<uint64_t>(n_cells)) {
      throw std::runtime_error(
          "disk_lsi_cache_aat_impl: invalid band header dimensions in " +
          fpath);
    }
    const std::size_t n_rec = static_cast<std::size_t>(hdr.n_nonempty_cols);
    const std::size_t n_peaks = static_cast<std::size_t>(hdr.n_peaks);
    const uint64_t payload_u64 = static_cast<uint64_t>(payload_bytes);
    thismatrix_parallel::parallel_for_static(
        n_rec, threads, [&](int, std::size_t i_beg, std::size_t i_end) {
          for (std::size_t i = i_beg; i < i_end; ++i) {
            const uint64_t off = offs_p[i];
            if ((off & 7U) != 0U || off > payload_u64 ||
                payload_u64 - off < 8U) {
              throw std::runtime_error(
                  "disk_lsi_cache_aat_impl: corrupt column header in " + fpath);
            }
            const uint32_t* rh = reinterpret_cast<const uint32_t*>(base + off);
            const uint32_t out_c = rh[0];
            const uint32_t cnt = rh[1];
            if (out_c >= static_cast<uint32_t>(n_cells) || cnt == 0 ||
                cnt > hdr.n_peaks) {
              throw std::runtime_error(
                  "disk_lsi_cache_aat_impl: corrupt column payload in " +
                  fpath);
            }
            const uint32_t pad_u16 = (4U - (cnt & 3U)) & 3U;
            const uint64_t rem = payload_u64 - off - 8U;
            const uint64_t val_bytes =
                static_cast<uint64_t>(cnt) * sizeof(double);
            const uint64_t row_bytes =
                (static_cast<uint64_t>(cnt) + static_cast<uint64_t>(pad_u16)) *
                sizeof(uint16_t);
            if (val_bytes > rem || row_bytes > rem - val_bytes) {
              throw std::runtime_error(
                  "disk_lsi_cache_aat_impl: corrupt column payload in " +
                  fpath);
            }
            const double* vals =
                reinterpret_cast<const double*>(base + off + 8U);
            const uint16_t* rows =
                reinterpret_cast<const uint16_t*>(vals + cnt);
            for (uint32_t k = 0; k < cnt; ++k) {
              const uint16_t r = rows[k];
              if (r >= hdr.n_peaks || (k > 0 && r <= rows[k - 1])) {
                throw std::runtime_error(
                    "disk_lsi_cache_aat_impl: invalid or unsorted row index "
                    "in " +
                    fpath);
              }
            }
          }
        });

    {
      std::vector<uint8_t> seen_col(static_cast<std::size_t>(n_cells), 0);
      for (std::size_t i = 0; i < n_rec; ++i) {
        const uint32_t out_c =
            reinterpret_cast<const uint32_t*>(base + offs_p[i])[0];
        if (seen_col[static_cast<std::size_t>(out_c)]) {
          throw std::runtime_error(
              "disk_lsi_cache_aat_impl: duplicate column record in " + fpath);
        }
        seen_col[static_cast<std::size_t>(out_c)] = 1;
      }
    }

    W_band.assign(n_peaks * static_cast<std::size_t>(b), 0.0);
    double* wm = W_band.data();

    const int w_thr = std::min<int>(threads, static_cast<int>(n_peaks));
    thismatrix_parallel::parallel_regions(w_thr, [&](int tid, int nth) {
      const uint32_t p_beg =
          static_cast<uint32_t>((static_cast<uint64_t>(tid) * n_peaks) / nth);
      const uint32_t p_end = static_cast<uint32_t>(
          (static_cast<uint64_t>(tid + 1) * n_peaks) / nth);
      if (p_beg >= p_end) return;
      for (std::size_t i = 0; i < n_rec; ++i) {
        const uint8_t* ptr = base + offs_p[i];
        const uint32_t* rh = reinterpret_cast<const uint32_t*>(ptr);
        const uint32_t out_c = rh[0];
        const uint32_t cnt = rh[1];
        const double* vals = reinterpret_cast<const double*>(ptr + 8U);
        const uint16_t* rows = reinterpret_cast<const uint16_t*>(vals + cnt);
        if (static_cast<uint32_t>(rows[cnt - 1]) < p_beg ||
            static_cast<uint32_t>(rows[0]) >= p_end)
          continue;
        const uint16_t* it =
            (static_cast<uint32_t>(rows[0]) >= p_beg)
                ? rows
                : std::lower_bound(rows, rows + cnt,
                                   static_cast<uint16_t>(p_beg));
        uint32_t k = static_cast<uint32_t>(it - rows);
        const double* __restrict__ qrow =
            qtm + static_cast<std::size_t>(out_c) * b;
        for (; k < cnt && static_cast<uint32_t>(rows[k]) < p_end; ++k) {
          const double a = vals[k];
          double* __restrict__ wrow =
              wm + static_cast<std::size_t>(rows[k]) * b;
          for (int j = 0; j < b; ++j) wrow[j] += a * qrow[j];
        }
      }
    });

    const std::size_t chunk_sz = 256;
    const std::size_t n_chunks = (n_rec + chunk_sz - 1) / chunk_sz;
    thismatrix_parallel::parallel_for_dynamic(
        n_chunks, threads, [&](int tid, std::size_t ch) {
          const std::size_t i_beg = ch * chunk_sz;
          const std::size_t i_end = std::min(n_rec, i_beg + chunk_sz);
          double* __restrict__ zacc =
              thr_zacc[static_cast<std::size_t>(tid)].data();
          for (std::size_t i = i_beg; i < i_end; ++i) {
            const uint8_t* ptr = base + offs_p[i];
            const uint32_t* rh = reinterpret_cast<const uint32_t*>(ptr);
            const uint32_t out_c = rh[0];
            const uint32_t cnt = rh[1];
            const double* vals = reinterpret_cast<const double*>(ptr + 8U);
            const uint16_t* rows =
                reinterpret_cast<const uint16_t*>(vals + cnt);
            std::memset(zacc, 0, static_cast<std::size_t>(b) * sizeof(double));
            uint32_t k = 0;
            for (; k + 3 < cnt; k += 4) {
              const double a0 = vals[k];
              const double a1 = vals[k + 1];
              const double a2 = vals[k + 2];
              const double a3 = vals[k + 3];
              const double* __restrict__ w0 =
                  wm + static_cast<std::size_t>(rows[k]) * b;
              const double* __restrict__ w1 =
                  wm + static_cast<std::size_t>(rows[k + 1]) * b;
              const double* __restrict__ w2 =
                  wm + static_cast<std::size_t>(rows[k + 2]) * b;
              const double* __restrict__ w3 =
                  wm + static_cast<std::size_t>(rows[k + 3]) * b;
              for (int j = 0; j < b; ++j) {
                zacc[j] = (((zacc[j] + a0 * w0[j]) + a1 * w1[j]) + a2 * w2[j]) +
                          a3 * w3[j];
              }
            }
            for (; k < cnt; ++k) {
              const double a = vals[k];
              const double* __restrict__ wrow =
                  wm + static_cast<std::size_t>(rows[k]) * b;
              for (int j = 0; j < b; ++j) zacc[j] += a * wrow[j];
            }
            double* __restrict__ zrow =
                ztm + static_cast<std::size_t>(out_c) * b;
            for (int j = 0; j < b; ++j) zrow[j] += zacc[j];
          }
        });
  }

  return Zt;
}

// [[Rcpp::export]]
NumericMatrix disk_spmm_right_impl(std::string path, IntegerVector row_idx,
                                   IntegerVector col_idx, int transform_code,
                                   NumericVector col_scale, NumericMatrix B,
                                   int n_threads = 0) {
  auto meta_ptr = thismatrix_disk::get_disk_meta(path);
  const thismatrix_disk::DiskMeta& meta = *meta_ptr;
  thismatrix_disk::RowProjection rp =
      thismatrix_disk::build_row_projection(meta.hdr.nrow, row_idx);
  int view_ncol = 0;
  auto plan = thismatrix_disk::build_block_col_plan(meta, col_idx, view_ncol);
  if (transform_code && col_scale.size() != view_ncol) {
    throw std::runtime_error("disk_spmm_right_impl: col_scale length mismatch");
  }
  const int nr = rp.view_nrow;
  const int k = B.ncol();
  if (B.nrow() != view_ncol) {
    throw std::runtime_error("disk_spmm_right_impl: non-conformable arguments");
  }
  NumericMatrix out(nr, k);
  if (nr == 0 || k == 0 || view_ncol == 0 || plan.empty()) return out;

  const double* bp = REAL(B);
  std::vector<double> Bt(static_cast<std::size_t>(view_ncol) *
                         static_cast<std::size_t>(k));
  for (int j = 0; j < k; ++j) {
    const double* bcol =
        bp + static_cast<std::size_t>(j) * static_cast<std::size_t>(view_ncol);
    for (int c = 0; c < view_ncol; ++c) {
      Bt[static_cast<std::size_t>(c) * static_cast<std::size_t>(k) +
         static_cast<std::size_t>(j)] = bcol[c];
    }
  }

  std::vector<double> out_rm(
      static_cast<std::size_t>(nr) * static_cast<std::size_t>(k), 0.0);
  double* orm = out_rm.data();
  const thismatrix_disk::EntryTransform entry_value(transform_code, col_scale, meta.hdr.nrow);
  const double* cscale_p = col_scale.size() > 0 ? REAL(col_scale) : nullptr;
  const int threads = omp_thread_count(
      n_threads, std::max<int>(nr, static_cast<int>(plan.size())));
  thismatrix_disk::ParallelFileReader reader(
      thismatrix_disk::join_path(path, "data.bin"), threads);
  const std::size_t bb = std::max<std::size_t>(
      1, std::min<std::size_t>(
             plan.size(),
             std::max<std::size_t>(
                 static_cast<std::size_t>(threads),
                 8192U / std::max<uint32_t>(1U, meta.hdr.block_cols))));
  std::vector<thismatrix_disk::DecodedBlockCompact> decoded(bb);
  std::vector<std::vector<uint8_t>> raw_idx_buf(
      static_cast<std::size_t>(threads));
  std::vector<std::vector<uint8_t>> raw_val_buf(
      static_cast<std::size_t>(threads));
  const uint32_t base_nr = static_cast<uint32_t>(meta.hdr.nrow);

  for (std::size_t p0 = 0; p0 < plan.size(); p0 += bb) {
    Rcpp::checkUserInterrupt();
    const std::size_t cnt = std::min(bb, plan.size() - p0);
    const int io_thr = omp_thread_count(n_threads, static_cast<int>(cnt));
    thismatrix_parallel::parallel_for_dynamic(
        cnt, io_thr, [&](int tid, std::size_t bi) {
          const std::size_t ut = static_cast<std::size_t>(tid);
          thismatrix_disk::decode_block_compact(
              meta, reader, plan[p0 + bi].block_id, raw_idx_buf[ut],
              raw_val_buf[ut], decoded[bi], tid, plan[p0 + bi].max_col);
        });

    std::vector<std::tuple<std::size_t, uint32_t, int>> batch_cols;
    for (std::size_t bi = 0; bi < cnt; ++bi) {
      for (const auto& pc : plan[p0 + bi].cols)
        batch_cols.emplace_back(bi, pc.first, pc.second);
    }
    const std::size_t nb_cols = batch_cols.size();

    const int r_thr = std::min<int>(threads, nr);
    thismatrix_parallel::parallel_regions(r_thr, [&](int tid, int nth) {
      const int vr_lo =
          static_cast<int>((static_cast<int64_t>(tid) * nr) / nth);
      const int vr_hi =
          static_cast<int>((static_cast<int64_t>(tid + 1) * nr) / nth);
      if (vr_lo >= vr_hi) return;
      const uint32_t br_lo = rp.identity ? static_cast<uint32_t>(vr_lo) : 0U;
      const uint32_t br_hi =
          rp.identity ? static_cast<uint32_t>(vr_hi) : base_nr;
      for (std::size_t ci = 0; ci < nb_cols; ++ci) {
        const auto& blk = decoded[std::get<0>(batch_cols[ci])];
        const uint32_t lc = std::get<1>(batch_cols[ci]);
        const int out_c = std::get<2>(batch_cols[ci]);
        const double cs = cscale_p ? cscale_p[out_c] : 1.0;
        const double* __restrict__ brow =
            Bt.data() +
            static_cast<std::size_t>(out_c) * static_cast<std::size_t>(k);
        uint32_t kb = blk.col_ptr[lc];
        uint32_t ke = blk.col_ptr[lc + 1];
        if (rp.identity) {
          thismatrix_disk::find_row_band_u32(blk.row_idx.data(), kb, ke, br_lo,
                                             br_hi, kb, ke);
          for (uint32_t q = kb; q < ke; ++q) {
            const double v = entry_value(blk.val_at(q), cs, blk.row_idx[q]);
            if (v == 0.0) continue;
            double* __restrict__ orow =
                orm + static_cast<std::size_t>(blk.row_idx[q]) *
                          static_cast<std::size_t>(k);
            for (int j = 0; j < k; ++j) orow[j] += v * brow[j];
          }
        } else if (!rp.has_duplicates) {
          for (uint32_t q = kb; q < ke; ++q) {
            const int vr = rp.single_map[blk.row_idx[q]];
            if (vr < vr_lo || vr >= vr_hi) continue;
            const double v = entry_value(blk.val_at(q), cs, blk.row_idx[q]);
            if (v == 0.0) continue;
            double* __restrict__ orow = orm + static_cast<std::size_t>(vr) *
                                                  static_cast<std::size_t>(k);
            for (int j = 0; j < k; ++j) orow[j] += v * brow[j];
          }
        } else {
          for (uint32_t q = kb; q < ke; ++q) {
            const auto& vlist = rp.multi_map[blk.row_idx[q]];
            if (vlist.empty()) continue;
            const double v = entry_value(blk.val_at(q), cs, blk.row_idx[q]);
            if (v == 0.0) continue;
            for (int vr : vlist) {
              if (vr < vr_lo || vr >= vr_hi) continue;
              double* __restrict__ orow = orm + static_cast<std::size_t>(vr) *
                                                    static_cast<std::size_t>(k);
              for (int j = 0; j < k; ++j) orow[j] += v * brow[j];
            }
          }
        }
      }
    });
  }

  double* op = REAL(out);
  for (int j = 0; j < k; ++j) {
    double* ocol =
        op + static_cast<std::size_t>(j) * static_cast<std::size_t>(nr);
    for (int r = 0; r < nr; ++r) {
      ocol[r] = orm[static_cast<std::size_t>(r) * static_cast<std::size_t>(k) +
                    static_cast<std::size_t>(j)];
    }
  }
  return out;
}

// [[Rcpp::export]]
NumericMatrix disk_spmm_left_impl(std::string path, IntegerVector row_idx,
                                  IntegerVector col_idx, int transform_code,
                                  NumericVector col_scale, NumericMatrix B,
                                  int n_threads = 0) {
  auto meta_ptr = thismatrix_disk::get_disk_meta(path);
  const thismatrix_disk::DiskMeta& meta = *meta_ptr;
  thismatrix_disk::RowProjection rp =
      thismatrix_disk::build_row_projection(meta.hdr.nrow, row_idx);
  int view_ncol = 0;
  auto plan = thismatrix_disk::build_block_col_plan(meta, col_idx, view_ncol);
  if (transform_code && col_scale.size() != view_ncol) {
    throw std::runtime_error("disk_spmm_left_impl: col_scale length mismatch");
  }
  const int nr = rp.view_nrow;
  const int k = B.ncol();
  if (B.nrow() != nr) {
    throw std::runtime_error("disk_spmm_left_impl: non-conformable arguments");
  }
  NumericMatrix out(view_ncol, k);
  if (nr == 0 || k == 0 || view_ncol == 0 || plan.empty()) return out;

  const double* bp = REAL(B);
  std::vector<double> Bt(static_cast<std::size_t>(nr) *
                         static_cast<std::size_t>(k));
  for (int j = 0; j < k; ++j) {
    const double* bcol =
        bp + static_cast<std::size_t>(j) * static_cast<std::size_t>(nr);
    for (int r = 0; r < nr; ++r) {
      Bt[static_cast<std::size_t>(r) * static_cast<std::size_t>(k) +
         static_cast<std::size_t>(j)] = bcol[r];
    }
  }

  double* op = REAL(out);
  const thismatrix_disk::EntryTransform entry_value(transform_code, col_scale, meta.hdr.nrow);
  const double* cscale_p = col_scale.size() > 0 ? REAL(col_scale) : nullptr;
  const int threads =
      omp_thread_count(n_threads, static_cast<int>(plan.size()));
  thismatrix_disk::ParallelFileReader reader(
      thismatrix_disk::join_path(path, "data.bin"), threads);
  std::vector<std::vector<uint8_t>> raw_idx_buf(
      static_cast<std::size_t>(threads));
  std::vector<std::vector<uint8_t>> raw_val_buf(
      static_cast<std::size_t>(threads));
  std::vector<thismatrix_disk::DecodedBlockCompact> blk_buf(
      static_cast<std::size_t>(threads));
  std::vector<std::vector<double>> thr_acc(
      static_cast<std::size_t>(threads),
      std::vector<double>(static_cast<std::size_t>(k) + 8U));

  thismatrix_parallel::parallel_for_dynamic(
      plan.size(), threads, [&](int tid, std::size_t pi) {
        const auto& sel = plan[pi];
        const std::size_t ut = static_cast<std::size_t>(tid);
        auto& blk = blk_buf[ut];
        double* __restrict__ acc = thr_acc[ut].data();
        thismatrix_disk::decode_block_compact(
            meta, reader, sel.block_id, raw_idx_buf[ut], raw_val_buf[ut], blk,
            tid, sel.max_col, thismatrix_disk::compact_filter(rp));
        for (const auto& pair_c : sel.cols) {
          const uint32_t lc = pair_c.first;
          const int out_c = pair_c.second;
          const double cs = cscale_p ? cscale_p[out_c] : 1.0;
          std::memset(acc, 0, static_cast<std::size_t>(k) * sizeof(double));
          const uint32_t k0 = blk.col_ptr[lc];
          const uint32_t k1 = blk.col_ptr[lc + 1];
          if (!rp.identity && blk.dtype == thismatrix_disk::kDtypeUint32 &&
              transform_code == thismatrix_disk::kTransformLog1pNorm &&
              k1 - k0 >= 512U && nr >= 128) {
            const thismatrix_disk::CountLogTable table(cs, false);
            for (uint32_t q = k0; q < k1; ++q) {
              const uint32_t row = blk.row_idx[q];
              const int first = rp.single_map[row];
              if (first < 0) continue;
              const uint32_t count = blk.val_u32[q];
              const double v = count < table.size
                  ? table.logs[count]
                  : thismatrix_disk::apply_transform(count, transform_code, cs);
              if (v == 0.0) continue;
              auto add = [&](int vr) {
                const double* brow = Bt.data() + static_cast<std::size_t>(vr) * k;
                for (int j = 0; j < k; ++j) acc[j] += v * brow[j];
              };
              if (rp.has_duplicates) {
                for (int vr : rp.multi_map[row]) add(vr);
              } else {
                add(first);
              }
            }
          } else if (rp.identity) {
            for (uint32_t q = k0; q < k1; ++q) {
              const double v = entry_value(blk.val_at(q), cs, blk.row_idx[q]);
              if (v == 0.0) continue;
              const double* __restrict__ brow =
                  Bt.data() + static_cast<std::size_t>(blk.row_idx[q]) *
                                  static_cast<std::size_t>(k);
              for (int j = 0; j < k; ++j) acc[j] += v * brow[j];
            }
          } else if (!rp.has_duplicates) {
            for (uint32_t q = k0; q < k1; ++q) {
              const int vr = rp.single_map[blk.row_idx[q]];
              if (vr < 0) continue;
              const double v = entry_value(blk.val_at(q), cs, blk.row_idx[q]);
              if (v == 0.0) continue;
              const double* __restrict__ brow =
                  Bt.data() +
                  static_cast<std::size_t>(vr) * static_cast<std::size_t>(k);
              for (int j = 0; j < k; ++j) acc[j] += v * brow[j];
            }
          } else {
            for (uint32_t q = k0; q < k1; ++q) {
              const auto& vlist = rp.multi_map[blk.row_idx[q]];
              if (vlist.empty()) continue;
              const double v = entry_value(blk.val_at(q), cs, blk.row_idx[q]);
              if (v == 0.0) continue;
              for (int vr : vlist) {
                const double* __restrict__ brow =
                    Bt.data() +
                    static_cast<std::size_t>(vr) * static_cast<std::size_t>(k);
                for (int j = 0; j < k; ++j) acc[j] += v * brow[j];
              }
            }
          }
          for (int j = 0; j < k; ++j) {
            op[static_cast<std::size_t>(j) *
                   static_cast<std::size_t>(view_ncol) +
               static_cast<std::size_t>(out_c)] = acc[j];
          }
        }
      });
  return out;
}

// [[Rcpp::export]]
List disk_group_stats_impl(std::string path, IntegerVector row_idx,
                           IntegerVector col_idx, int transform_code,
                           NumericVector col_scale, IntegerVector group_idx,
                           int n_groups, bool compute_expm1 = false,
                           bool compute_m2 = false, int n_threads = 0,
                           bool reduce_only = false) {
  auto meta_ptr = thismatrix_disk::get_disk_meta(path);
  const thismatrix_disk::DiskMeta& meta = *meta_ptr;
  thismatrix_disk::RowProjection rp =
      thismatrix_disk::build_row_projection(meta.hdr.nrow, row_idx);
  int view_ncol = 0;
  auto plan = thismatrix_disk::build_block_col_plan(meta, col_idx, view_ncol);
  if (transform_code && col_scale.size() != view_ncol) {
    throw std::runtime_error(
        "disk_group_stats_impl: col_scale length mismatch");
  }
  if (n_groups < 1 || group_idx.size() != view_ncol) {
    throw std::runtime_error(
        "disk_group_stats_impl: invalid group_idx or n_groups");
  }
  const int nr = rp.view_nrow;
  const int* gp = INTEGER(group_idx);
  IntegerVector n_cells(n_groups, 0);
  int* ncp = INTEGER(n_cells);
  for (int c = 0; c < view_ncol; ++c) {
    const int g = gp[c];
    if (g == -1) continue;
    if (g == NA_INTEGER || g < 0 || g >= n_groups) {
      throw std::runtime_error("disk_group_stats_impl: group_idx out of range");
    }
    ++ncp[g];
  }

  if (reduce_only && !rp.identity && !rp.has_duplicates && nr > 0 &&
      view_ncol > 0 && view_ncol <= (1 << 21) && !compute_m2 && !compute_expm1 &&
      transform_code == thismatrix_disk::kTransformNone &&
      meta.hdr.dtype == thismatrix_disk::kDtypeUint32 && !plan.empty()) {
    const int workers = omp_thread_count(n_threads, static_cast<int>(plan.size()));
    const std::size_t width = static_cast<std::size_t>(nr) * n_groups;
    if (width <= (1U << 22) / static_cast<unsigned>(workers)) {
      thismatrix_disk::ParallelFileReader reader(
          thismatrix_disk::join_path(path, "data.bin"), workers);
      std::vector<std::vector<double>> sums(workers, std::vector<double>(width));
      std::vector<thismatrix_disk::DecodedBlockCompact> blocks(workers);
      std::vector<std::vector<uint8_t>> indices(workers), values(workers);
      const std::size_t batch = static_cast<std::size_t>(workers) * 16;
      for (std::size_t start = 0; start < plan.size(); start += batch) {
        Rcpp::checkUserInterrupt();
        thismatrix_parallel::parallel_for_dynamic(
            std::min(batch, plan.size() - start), workers, [&](int tid, std::size_t i) {
              const auto& sel = plan[start + i];
              auto& block = blocks[tid];
              thismatrix_disk::decode_block_compact(
                  meta, reader, sel.block_id, indices[tid], values[tid],
                  block, tid, sel.max_col);
              for (const auto& pc : sel.cols) {
                const int g = gp[pc.second];
                if (g < 0) continue;
                double* dest = sums[tid].data() + static_cast<std::size_t>(g) * nr;
                const uint32_t end = block.col_ptr[pc.first + 1];
                for (uint32_t q = block.col_ptr[pc.first]; q < end; ++q) {
                  const int row = rp.single_map[block.row_idx[q]];
                  if (row >= 0) dest[row] += block.val_u32[q];
                }
              }
            });
      }
      NumericMatrix total(nr, n_groups);
      double* out = REAL(total);
      for (const auto& part : sums)
        for (std::size_t j = 0; j < width; ++j) out[j] += part[j];
      return List::create(Named("sum") = total, Named("n_cells") = n_cells);
    }
  }

  const bool reduced_expm1 = reduce_only && !compute_m2 && compute_expm1 &&
      rp.identity && meta.hdr.dtype == thismatrix_disk::kDtypeUint32 &&
      transform_code == thismatrix_disk::kTransformLog1pNorm;
  const bool skip_mean_nnz = reduce_only && !compute_m2;
  NumericMatrix sum_mat(reduced_expm1 ? 0 : nr, reduced_expm1 ? 0 : n_groups);
  NumericMatrix mean_mat(skip_mean_nnz ? 0 : nr, skip_mean_nnz ? 0 : n_groups);
  NumericMatrix nnz_mat(skip_mean_nnz ? 0 : nr, skip_mean_nnz ? 0 : n_groups);
  NumericMatrix expm1_mat(compute_expm1 ? nr : 0, compute_expm1 ? n_groups : 0);
  NumericMatrix m2_mat(compute_m2 ? nr : 0, compute_m2 ? n_groups : 0);
  if (nr == 0 || view_ncol == 0 || plan.empty()) {
    if (skip_mean_nnz) {
      List res = List::create(Named("n_cells") = n_cells);
      if (reduced_expm1) {
        res["sum_expm1"] = expm1_mat;
      } else {
        res["sum"] = sum_mat;
        if (compute_expm1) res["sum_expm1"] = expm1_mat;
      }
      return res;
    }
    List res = List::create(Named("sum") = sum_mat, Named("mean") = mean_mat,
                            Named("nnz") = nnz_mat, Named("n_cells") = n_cells);
    if (compute_expm1) res["sum_expm1"] = expm1_mat;
    if (compute_m2) res["m2"] = m2_mat;
    return res;
  }

  const std::size_t nr_sz = static_cast<std::size_t>(nr);
  const std::size_t ng_sz = static_cast<std::size_t>(n_groups);
  const bool direct_counts = rp.identity && !compute_m2 &&
      meta.hdr.dtype == thismatrix_disk::kDtypeUint32 &&
      transform_code == thismatrix_disk::kTransformNone && !compute_expm1;
  const bool direct_log = rp.identity && !compute_m2 &&
      meta.hdr.dtype == thismatrix_disk::kDtypeUint32 &&
      transform_code == thismatrix_disk::kTransformLog1pNorm;
  const bool direct = direct_counts || direct_log;
  double* sp = REAL(sum_mat);
  double* mp = REAL(mean_mat);
  double* np = REAL(nnz_mat);
  double* ep = compute_expm1 ? REAL(expm1_mat) : nullptr;
  const std::size_t scratch_size = direct ? 0 : nr_sz * ng_sz;
  std::vector<double> sum_rm(scratch_size, 0.0);
  std::vector<uint64_t> nnz_rm(
      (direct || skip_mean_nnz) ? 0 : nr_sz * ng_sz, 0);
  std::vector<double> expm1_rm(compute_expm1 ? scratch_size : 0, 0.0);
  std::vector<double> mu_rm(compute_m2 ? nr_sz * ng_sz : 0, 0.0);
  std::vector<double> m2_rm(compute_m2 ? nr_sz * ng_sz : 0, 0.0);
  std::vector<uint64_t> seen_g(ng_sz, 0);

  const thismatrix_disk::EntryTransform entry_value(transform_code, col_scale, meta.hdr.nrow);
  const double* cscale_p = col_scale.size() > 0 ? REAL(col_scale) : nullptr;
  const int threads = omp_thread_count(
      n_threads, std::max<int>(nr, static_cast<int>(plan.size())));
  thismatrix_disk::ParallelFileReader reader(
      thismatrix_disk::join_path(path, "data.bin"), threads);
  const std::size_t bb = std::max<std::size_t>(
      1, std::min<std::size_t>(
             plan.size(),
             std::max<std::size_t>(
                 static_cast<std::size_t>(threads),
                 (compute_m2 ? 8192U : 4096U) /
                     std::max<uint32_t>(1U, meta.hdr.block_cols))));
  std::vector<thismatrix_disk::DecodedBlockCompact> decoded(bb);
  std::vector<std::vector<uint8_t>> raw_idx_buf(
      static_cast<std::size_t>(threads));
  std::vector<std::vector<uint8_t>> raw_val_buf(
      static_cast<std::size_t>(threads));
  const uint32_t base_nr = static_cast<uint32_t>(meta.hdr.nrow);

  const int r_thr = std::min<int>(threads, nr);
  std::vector<std::vector<double>> thr_bsum(static_cast<std::size_t>(r_thr));
  std::vector<std::vector<double>> thr_bmu(static_cast<std::size_t>(r_thr));
  std::vector<std::vector<double>> thr_bm2(static_cast<std::size_t>(r_thr));
  std::vector<std::vector<uint32_t>> thr_bnnz(static_cast<std::size_t>(r_thr));

  for (std::size_t p0 = 0; p0 < plan.size(); p0 += bb) {
    Rcpp::checkUserInterrupt();
    const std::size_t cnt = std::min(bb, plan.size() - p0);
    const int io_thr = omp_thread_count(n_threads, static_cast<int>(cnt));
    thismatrix_parallel::parallel_for_dynamic(
        cnt, io_thr, [&](int tid, std::size_t bi) {
          const std::size_t ut = static_cast<std::size_t>(tid);
          thismatrix_disk::decode_block_compact(
              meta, reader, plan[p0 + bi].block_id, raw_idx_buf[ut],
              raw_val_buf[ut], decoded[bi], tid, plan[p0 + bi].max_col);
        });

    std::vector<std::tuple<std::size_t, uint32_t, int, int>> batch_cols;
    std::vector<uint32_t> batch_ng(ng_sz, 0);
    for (std::size_t bi = 0; bi < cnt; ++bi) {
      for (const auto& pc : plan[p0 + bi].cols) {
        const int g = gp[pc.second];
        if (g < 0) continue;
        batch_cols.emplace_back(bi, pc.first, pc.second, g);
        ++batch_ng[static_cast<std::size_t>(g)];
      }
    }
    const std::size_t nb_cols = batch_cols.size();
    if (nb_cols == 0) continue;

    if (direct && n_groups > 1 && nb_cols > ng_sz) {
      std::vector<std::size_t> offsets(ng_sz);
      for (std::size_t g = 1; g < ng_sz; ++g)
        offsets[g] = offsets[g - 1] + batch_ng[g - 1];
      decltype(batch_cols) grouped(nb_cols);
      for (const auto& col : batch_cols)
        grouped[offsets[static_cast<std::size_t>(std::get<3>(col))]++] = col;
      batch_cols.swap(grouped);
    }

    thismatrix_parallel::parallel_regions(r_thr, [&](int tid, int nth) {
      const int vr_lo =
          static_cast<int>((static_cast<int64_t>(tid) * nr) / nth);
      const int vr_hi =
          static_cast<int>((static_cast<int64_t>(tid + 1) * nr) / nth);
      if (vr_lo >= vr_hi) return;
      const std::size_t band_n = static_cast<std::size_t>(vr_hi - vr_lo);
      const std::size_t ut = static_cast<std::size_t>(tid);
      const bool split_base = !rp.identity && !compute_m2;
      const uint32_t br_lo = static_cast<uint32_t>(
          (static_cast<uint64_t>(tid) * base_nr) / nth);
      const uint32_t br_hi = static_cast<uint32_t>(
          (static_cast<uint64_t>(tid + 1) * base_nr) / nth);

      double* bsum_p = nullptr;
      double* bmu_p = nullptr;
      double* bm2_p = nullptr;
      uint32_t* bnnz_p = nullptr;
      if (compute_m2) {
        thr_bsum[ut].assign(band_n * ng_sz, 0.0);
        thr_bmu[ut].assign(band_n * ng_sz, 0.0);
        thr_bm2[ut].assign(band_n * ng_sz, 0.0);
        thr_bnnz[ut].assign(band_n * ng_sz, 0U);
        bsum_p = thr_bsum[ut].data();
        bmu_p = thr_bmu[ut].data();
        bm2_p = thr_bm2[ut].data();
        bnnz_p = thr_bnnz[ut].data();
      }

      auto visit_entry = [&](int vr, int g, double v) {
        const std::size_t idx_global =
            static_cast<std::size_t>(vr) * ng_sz + static_cast<std::size_t>(g);
        sum_rm[idx_global] += v;
        if (!skip_mean_nnz && v > 0.0) ++nnz_rm[idx_global];
        if (compute_expm1) expm1_rm[idx_global] += std::expm1(v);
        if (compute_m2) {
          const std::size_t idx_loc =
              static_cast<std::size_t>(vr - vr_lo) * ng_sz +
              static_cast<std::size_t>(g);
          bsum_p[idx_loc] += v;
          ++bnnz_p[idx_loc];
        }
      };

      for (std::size_t ci = 0; ci < nb_cols; ++ci) {
        const auto& blk = decoded[std::get<0>(batch_cols[ci])];
        const uint32_t lc = std::get<1>(batch_cols[ci]);
        const int out_c = std::get<2>(batch_cols[ci]);
        const int g = std::get<3>(batch_cols[ci]);
        const double cs = cscale_p ? cscale_p[out_c] : 1.0;
        uint32_t kb = blk.col_ptr[lc];
        uint32_t ke = blk.col_ptr[lc + 1];
        if (kb == ke) continue;
        if (rp.identity || split_base) {
          thismatrix_disk::find_row_band_u32(blk.row_idx.data(), kb, ke, br_lo,
                                             br_hi, kb, ke);
        }
        if (rp.identity) {
          if (direct) {
            const std::size_t off = static_cast<std::size_t>(g) * nr_sz;
            if (skip_mean_nnz && direct_counts) {
              for (uint32_t q = kb; q < ke; ++q)
                sp[off + blk.row_idx[q]] += blk.val_u32[q];
            } else if (reduced_expm1) {
              const thismatrix_disk::CountLogTable table(cs, true);
              for (uint32_t q = kb; q < ke; ++q) {
                const uint32_t count = blk.val_u32[q];
                ep[off + blk.row_idx[q]] += count < table.size
                    ? table.linear[count]
                    : std::expm1(thismatrix_disk::apply_transform(count, transform_code, cs));
              }
            } else if (skip_mean_nnz) {
              if (ke - kb >= 64U) {
                const thismatrix_disk::CountLogTable table(cs, false);
                for (uint32_t q = kb; q < ke; ++q) {
                  const uint32_t count = blk.val_u32[q];
                  const double v = count < table.size
                      ? table.logs[count]
                      : thismatrix_disk::apply_transform(count, transform_code, cs);
                  if (v != 0.0) sp[off + blk.row_idx[q]] += v;
                }
              } else {
                for (uint32_t q = kb; q < ke; ++q) {
                  const double v = entry_value(blk.val_u32[q], cs, blk.row_idx[q]);
                  if (v != 0.0) sp[off + blk.row_idx[q]] += v;
                }
              }
            } else if (direct_counts) {
              for (uint32_t q = kb; q < ke; ++q) {
                const uint32_t count = blk.val_u32[q];
                if (count == 0U) continue;
                const std::size_t idx = off + blk.row_idx[q];
                sp[idx] += count;
                ++np[idx];
              }
            } else if (ke - kb >= 64U) {
              const thismatrix_disk::CountLogTable table(cs, compute_expm1);
              for (uint32_t q = kb; q < ke; ++q) {
                const uint32_t count = blk.val_u32[q];
                const double v = count < table.size
                    ? table.logs[count]
                    : thismatrix_disk::apply_transform(count, transform_code, cs);
                if (v == 0.0) continue;
                const std::size_t idx = off + blk.row_idx[q];
                sp[idx] += v;
                if (v > 0.0) ++np[idx];
                if (compute_expm1)
                  ep[idx] += count < table.size ? table.linear[count] : std::expm1(v);
              }
            } else {
              for (uint32_t q = kb; q < ke; ++q) {
                const double v = entry_value(blk.val_u32[q], cs, blk.row_idx[q]);
                if (v == 0.0) continue;
                const std::size_t idx = off + blk.row_idx[q];
                sp[idx] += v;
                if (v > 0.0) ++np[idx];
                if (compute_expm1) ep[idx] += std::expm1(v);
              }
            }
            continue;
          }
          for (uint32_t q = kb; q < ke; ++q) {
            const double v = entry_value(blk.val_at(q), cs, blk.row_idx[q]);
            if (v == 0.0) continue;
            visit_entry(static_cast<int>(blk.row_idx[q]), g, v);
          }
        } else if (!rp.has_duplicates) {
          for (uint32_t q = kb; q < ke; ++q) {
            const int vr = rp.single_map[blk.row_idx[q]];
            if (vr < 0 || (!split_base && (vr < vr_lo || vr >= vr_hi))) continue;
            const double v = entry_value(blk.val_at(q), cs, blk.row_idx[q]);
            if (v == 0.0) continue;
            visit_entry(vr, g, v);
          }
        } else {
          for (uint32_t q = kb; q < ke; ++q) {
            const auto& vlist = rp.multi_map[blk.row_idx[q]];
            if (vlist.empty()) continue;
            const double v = entry_value(blk.val_at(q), cs, blk.row_idx[q]);
            if (v == 0.0) continue;
            for (int vr : vlist) {
              if (!split_base && (vr < vr_lo || vr >= vr_hi)) continue;
              visit_entry(vr, g, v);
            }
          }
        }
      }

      if (compute_m2) {
        for (std::size_t lr = 0; lr < band_n; ++lr) {
          const std::size_t roff = lr * ng_sz;
          for (std::size_t g = 0; g < ng_sz; ++g) {
            const uint32_t nb = batch_ng[g];
            if (nb > 0 && bnnz_p[roff + g] > 0) {
              bmu_p[roff + g] = bsum_p[roff + g] / static_cast<double>(nb);
            }
          }
        }
        for (std::size_t ci = 0; ci < nb_cols; ++ci) {
          const auto& blk = decoded[std::get<0>(batch_cols[ci])];
          const uint32_t lc = std::get<1>(batch_cols[ci]);
          const int out_c = std::get<2>(batch_cols[ci]);
          const int g = std::get<3>(batch_cols[ci]);
          const double cs = cscale_p ? cscale_p[out_c] : 1.0;
          uint32_t kb = blk.col_ptr[lc];
          uint32_t ke = blk.col_ptr[lc + 1];
          if (rp.identity) {
            thismatrix_disk::find_row_band_u32(blk.row_idx.data(), kb, ke,
                                               br_lo, br_hi, kb, ke);
            for (uint32_t q = kb; q < ke; ++q) {
              const double v = entry_value(blk.val_at(q), cs, blk.row_idx[q]);
              if (v == 0.0) continue;
              const std::size_t idx_loc =
                  static_cast<std::size_t>(static_cast<int>(blk.row_idx[q]) -
                                           vr_lo) *
                      ng_sz +
                  static_cast<std::size_t>(g);
              const double d = v - bmu_p[idx_loc];
              bm2_p[idx_loc] += d * d;
            }
          } else if (!rp.has_duplicates) {
            for (uint32_t q = kb; q < ke; ++q) {
              const int vr = rp.single_map[blk.row_idx[q]];
              if (vr < vr_lo || vr >= vr_hi) continue;
              const double v = entry_value(blk.val_at(q), cs, blk.row_idx[q]);
              if (v == 0.0) continue;
              const std::size_t idx_loc =
                  static_cast<std::size_t>(vr - vr_lo) * ng_sz +
                  static_cast<std::size_t>(g);
              const double d = v - bmu_p[idx_loc];
              bm2_p[idx_loc] += d * d;
            }
          } else {
            for (uint32_t q = kb; q < ke; ++q) {
              const auto& vlist = rp.multi_map[blk.row_idx[q]];
              if (vlist.empty()) continue;
              const double v = entry_value(blk.val_at(q), cs, blk.row_idx[q]);
              if (v == 0.0) continue;
              for (int vr : vlist) {
                if (vr < vr_lo || vr >= vr_hi) continue;
                const std::size_t idx_loc =
                    static_cast<std::size_t>(vr - vr_lo) * ng_sz +
                    static_cast<std::size_t>(g);
                const double d = v - bmu_p[idx_loc];
                bm2_p[idx_loc] += d * d;
              }
            }
          }
        }
        for (std::size_t lr = 0; lr < band_n; ++lr) {
          const std::size_t roff = lr * ng_sz;
          const std::size_t goff =
              static_cast<std::size_t>(vr_lo + static_cast<int>(lr)) * ng_sz;
          for (std::size_t g = 0; g < ng_sz; ++g) {
            const uint32_t nb_u = batch_ng[g];
            if (nb_u == 0) continue;
            const double nb = static_cast<double>(nb_u);
            double loc_m2 = bm2_p[roff + g];
            const double loc_mu = bmu_p[roff + g];
            if (bnnz_p[roff + g] > 0) {
              loc_m2 += loc_mu * loc_mu *
                        static_cast<double>(nb_u - bnnz_p[roff + g]);
            }
            const double cur_n = static_cast<double>(seen_g[g]);
            if (cur_n == 0.0) {
              mu_rm[goff + g] = loc_mu;
              m2_rm[goff + g] = loc_m2;
            } else {
              const double n_new = cur_n + nb;
              const double delta = loc_mu - mu_rm[goff + g];
              const double sb = nb / n_new;
              mu_rm[goff + g] += delta * sb;
              m2_rm[goff + g] += loc_m2 + delta * delta * (cur_n * sb);
            }
          }
        }
      }
    });
    for (std::size_t g = 0; g < ng_sz; ++g) seen_g[g] += batch_ng[g];
  }

  if (skip_mean_nnz) {
    if (!direct) {
      for (int g = 0; g < n_groups; ++g) {
        const std::size_t col_off = static_cast<std::size_t>(g) * nr_sz;
        for (int r = 0; r < nr; ++r) {
          const std::size_t rm_i =
              static_cast<std::size_t>(r) * ng_sz + static_cast<std::size_t>(g);
          sp[col_off + static_cast<std::size_t>(r)] = sum_rm[rm_i];
          if (compute_expm1)
            ep[col_off + static_cast<std::size_t>(r)] = expm1_rm[rm_i];
        }
      }
    }
    List result = List::create(Named("n_cells") = n_cells);
    if (reduced_expm1) {
      result["sum_expm1"] = expm1_mat;
    } else {
      result["sum"] = sum_mat;
      if (compute_expm1) result["sum_expm1"] = expm1_mat;
    }
    return result;
  }
  double* m2p = compute_m2 ? REAL(m2_mat) : nullptr;
  for (int g = 0; g < n_groups; ++g) {
    const double inv_n = ncp[g] > 0 ? (1.0 / static_cast<double>(ncp[g])) : 0.0;
    const std::size_t col_off = static_cast<std::size_t>(g) * nr_sz;
    for (int r = 0; r < nr; ++r) {
      if (direct) {
        const std::size_t idx = col_off + static_cast<std::size_t>(r);
        mp[idx] = sp[idx] * inv_n;
        continue;
      }
      const std::size_t rm_i =
          static_cast<std::size_t>(r) * ng_sz + static_cast<std::size_t>(g);
      sp[col_off + static_cast<std::size_t>(r)] = sum_rm[rm_i];
      mp[col_off + static_cast<std::size_t>(r)] = sum_rm[rm_i] * inv_n;
      np[col_off + static_cast<std::size_t>(r)] =
          static_cast<double>(nnz_rm[rm_i]);
      if (compute_expm1)
        ep[col_off + static_cast<std::size_t>(r)] = expm1_rm[rm_i];
      if (compute_m2) m2p[col_off + static_cast<std::size_t>(r)] = m2_rm[rm_i];
    }
  }

  List res = List::create(Named("sum") = sum_mat, Named("mean") = mean_mat,
                          Named("nnz") = nnz_mat, Named("n_cells") = n_cells);
  if (compute_expm1) res["sum_expm1"] = expm1_mat;
  if (compute_m2) res["m2"] = m2_mat;
  return res;
}

namespace thismatrix_wilcox {

inline double wilcox_p_from_ranks(double rank_sum1, double tie_adjust_num,
                                  int n1, int n2, int reference) {
  const int n = n1 + n2;
  if (n <= 1 || n1 == 0 || n2 == 0) return 1.0;
  const double n1d = static_cast<double>(n1);
  const double n2d = static_cast<double>(n2);
  const double nd = static_cast<double>(n);
  const auto two_sided = [&](double z) {
    const double tail = -std::fabs(z);
    if (tail > -35.0) return 2.0 * R::pnorm(tail, 0.0, 1.0, true, false);
    const double lp = std::log(2.0) + R::pnorm(tail, 0.0, 1.0, true, true);
    if (lp < -716.0) return lp;
    if (lp > -700.0 || nd > 200000.0) return std::exp(lp);

    const double distance = std::fabs(rank_sum1 - n1d * (nd + 1.0) / 2.0) - 0.5;
    const double scale = 6.0 * nd * (nd - 1.0);
    const double square = distance * distance;
    const double numerator = square * scale;
    const double numerator_error = std::fma(square, scale, -numerator) +
        std::fma(distance, distance, -square) * scale;
    const double untied = nd * (nd - 1.0) * (nd + 1.0) - tie_adjust_num;
    const double denominator = n1d * n2d * untied;
    const double denominator_error = std::fma(n1d * n2d, untied, -denominator);
    const double half_z2 = numerator / denominator;
    const double residual = (std::fma(-half_z2, denominator, numerator) +
        numerator_error - half_z2 * denominator_error) / denominator;
    const double inverse_z2 = 0.5 / half_z2;
    double mills = 1.0;
    for (int k = 15; k >= 1; k -= 2) mills = 1.0 - k * inverse_z2 * mills;
    const double factor = 0.79788456080286535588 * std::sqrt(inverse_z2) * mills;
    return (std::exp(-700.0) * factor) * std::exp(700.0 - half_z2 - residual);
  };
  if (reference == 3 || reference == 4) {
    const double ab = n1d * n2d;
    const double variance = ab * ((nd * nd * nd - nd - tie_adjust_num) *
                                  (1.0 / (12.0 * (nd * nd - nd))));
    if (!R_finite(variance) || variance <= 0.0) return 1.0;
    double z = rank_sum1 - n1d * (n1d + 1.0) / 2.0 - 0.5 * ab;
    z = (z - (z > 0.0 ? 0.5 : z < 0.0 ? -0.5 : 0.0)) / std::sqrt(variance);
    return R_finite(z) ? two_sided(z) : 1.0;
  }
  if (reference > 0) {
    const double sigma = std::sqrt(
        (n1d * n2d / 12.0) * ((nd + 1.0) - tie_adjust_num / (nd * (nd - 1.0))));
    if (!R_finite(sigma) || sigma <= 0.0) return 1.0;
    double z = (rank_sum1 - n1d * (n1d + 1.0) / 2.0) - n1d * n2d / 2.0;
    z = (z - (z > 0.0 ? 0.5 : z < 0.0 ? -0.5 : 0.0)) / sigma;
    if (ISNAN(z)) return R_NaN;
    return two_sided(z);
  }
  const double u = n1d * n2d + n1d * (n1d + 1.0) / 2.0 - rank_sum1;
  const double mu = n1d * n2d / 2.0;
  double sigma2 = n1d * n2d * (nd + 1.0) / 12.0;
  if (tie_adjust_num > 0.0 && n > 1) {
    sigma2 *= (1.0 - tie_adjust_num / (nd * (nd + 1.0) * (nd - 1.0)));
  }
  if (!R_finite(sigma2) || sigma2 <= 0.0) return 1.0;
  const double sigma = std::sqrt(sigma2);
  const double tail_z = (std::fabs(u - mu) - 0.5) / sigma;
  if (tail_z >= 35.0) return two_sided(tail_z);
  const double less = R::pnorm((u - 0.5 - mu) / sigma, 0.0, 1.0, 0, 0);
  const double greater = R::pnorm((u + 0.5 - mu) / sigma, 0.0, 1.0, 1, 0);
  double p = 2.0 * std::min(less, greater);
  if (!R_finite(p)) return NA_REAL;
  return std::max(0.0, std::min(1.0, p));
}

struct ValGrp {
  double val;
  int32_t grp;
};

}

namespace count_ranks {
using Pair = std::array<uint32_t, 2>;
using Row = std::map<uint32_t, Pair>;
constexpr std::size_t width = 16;

struct Worker {
  std::vector<Pair> small;
  std::unordered_map<uint64_t, Pair> large;
  std::vector<uint8_t> raw_i, raw_x;
  thismatrix_disk::DecodedBlockCompact block;
};

static bool collect(const thismatrix_disk::DiskMeta& meta,
                    const std::vector<thismatrix_disk::BlockColSelection>& plan,
                    const std::vector<int>& map, const int* groups,
                    double cutoff, int requested, std::vector<Row>& result) {
  const int threads = omp_thread_count(requested, static_cast<int>(plan.size()));
  if (result.size() > 2000000 || result.size() * threads > 4000000) return false;
  std::vector<Worker> workers(threads);
  for (auto& w : workers) w.small.resize(width * result.size());
  thismatrix_disk::ParallelFileReader reader(
      thismatrix_disk::join_path(meta.dir, "data.bin"), threads);
  std::atomic<bool> overflow(false);
  const std::size_t cap = 4000000 / threads;
  for (std::size_t first = 0; first < plan.size(); first += threads * 4) {
    Rcpp::checkUserInterrupt();
    thismatrix_parallel::parallel_for_dynamic(
        std::min<std::size_t>(threads * 4, plan.size() - first), threads,
        [&](int tid, std::size_t k) {
          auto& w = workers[tid];
          auto& b = w.block;
          const auto& sel = plan[first + k];
          thismatrix_disk::decode_block_compact(meta, reader, sel.block_id,
              w.raw_i, w.raw_x, b, tid, sel.max_col);
          for (const auto& col : sel.cols) {
            if (overflow.load(std::memory_order_relaxed)) return;
            const int group = groups ? groups[col.second] : 0;
            if (group < 0) continue;
            for (uint32_t q = b.col_ptr[col.first]; q < b.col_ptr[col.first + 1]; ++q) {
              const int row = map[b.row_idx[q]];
              const uint32_t v = b.val_u32[q];
              if (row < 0 || v == 0 || v <= cutoff) continue;
              if (v < width) {
                ++w.small[row * width + v][group];
              } else {
                ++w.large[(static_cast<uint64_t>(row) << 32) | v][group];
                if (w.large.size() > cap) {
                  overflow.store(true, std::memory_order_relaxed);
                  return;
                }
              }
            }
          }
        });
    if (overflow.load()) return false;
  }
  for (const auto& w : workers) {
    for (std::size_t j = 0; j < w.small.size(); ++j) {
      const Pair& p = w.small[j];
      if (p[0] || p[1]) {
        auto& dst = result[j / width][j % width];
        dst[0] += p[0];
        dst[1] += p[1];
      }
    }
    for (const auto& kv : w.large) {
      auto& dst = result[kv.first >> 32][static_cast<uint32_t>(kv.first)];
      dst[0] += kv.second[0];
      dst[1] += kv.second[1];
    }
  }
  return true;
}

static SEXP distribution(std::string path, IntegerVector rows, IntegerVector cols, int threads) {
  auto meta = thismatrix_disk::get_disk_meta(path);
  if (meta->hdr.dtype != thismatrix_disk::kDtypeUint32) return R_NilValue;
  const auto rp = thismatrix_disk::build_row_projection(meta->hdr.nrow, rows);
  if (rp.has_duplicates || !rp.view_nrow) return R_NilValue;
  int nc = 0;
  auto plan = thismatrix_disk::build_block_col_plan(*meta, cols, nc);
  if (plan.empty()) return R_NilValue;
  std::vector<int> map(meta->hdr.nrow, -1);
  for (int i = 0; i < rp.view_nrow; ++i) map[rp.identity ? i : rows[i] - 1] = i;
  std::vector<Row> counts(rp.view_nrow);
  if (!collect(*meta, plan, map, nullptr, 0, threads, counts)) return R_NilValue;
  std::size_t total = 0;
  for (const auto& row : counts) total += row.size();
  IntegerVector offsets(counts.size() + 1);
  NumericVector value(total), freq(total);
  std::size_t pos = 0;
  for (std::size_t i = 0; i < counts.size(); ++i) {
    for (const auto& kv : counts[i]) {
      value[pos] = kv.first;
      freq[pos++] = kv.second[0];
    }
    offsets[i + 1] = pos;
  }
  return List::create(Named("p") = offsets, Named("value") = value, Named("freq") = freq);
}
}

namespace ordered_counts {

static unsigned bit_order(uint32_t x) {
#if defined(__GNUC__) || defined(__clang__)
  return 31U - __builtin_clz(x);
#else
  unsigned n = 0;
  while (x >>= 1) ++n;
  return n;
#endif
}

struct PackedWriter {
  uint8_t* dst;
  uint64_t bits = 0;
  unsigned used = 0;

  void put(uint32_t x, unsigned n) {
    bits |= static_cast<uint64_t>(x) << used;
    used += n;
    while (used >= 8) {
      *dst++ = static_cast<uint8_t>(bits);
      bits >>= 8;
      used -= 8;
    }
  }

  void unary(unsigned n) {
    while (n >= 32) {
      put(0, 32);
      n -= 32;
    }
    put(1U << n, n + 1);
  }

  void count(uint32_t x) {
    if (x == 1) return put(1, 1);
    const unsigned n = bit_order(x);
    unary(n);
    put(x ^ (1U << n), n);
  }
};

struct PackedReader {
  const uint8_t* src;
  const uint8_t* limit;
  uint64_t bits = 0;
  unsigned used = 0;

  uint32_t get(unsigned n) {
    while (used < n) {
      if (src == limit) throw std::runtime_error("Truncated packed count block");
      bits |= static_cast<uint64_t>(*src++) << used;
      used += 8;
    }
    const uint32_t x = static_cast<uint32_t>(bits) & ((1U << n) - 1);
    bits >>= n;
    used -= n;
    return x;
  }

  unsigned unary(unsigned maximum) {
    unsigned n = 0;
    while (!get(1)) {
      if (++n > maximum) throw std::runtime_error("Invalid packed count prefix");
    }
    return n;
  }

  uint32_t count() {
    const unsigned n = unary(31);
    return (1U << n) | get(n);
  }
};

using namespace thismatrix_disk;

static List stage(std::string path, IntegerVector rows, IntegerVector cols,
                  std::string dir, bool positions, int threads, bool replay) {
  auto meta = get_disk_meta(path);
  const auto rp = build_row_projection(meta->hdr.nrow, rows);
  int nc = 0;
  auto plan = build_block_col_plan(*meta, cols, nc);
  const int nr = rp.view_nrow;
  if (meta->hdr.dtype != kDtypeUint32 || rp.has_duplicates || !nr || !nc ||
      static_cast<uint64_t>(nr + 1U) * plan.size() > 64000000ULL)
    return List::create();
  for (const auto& sel : plan) {
    if (sel.cols.size() > 65535 || meta->blocks[sel.block_id].nnz_block > 32000000)
      return List::create();
  }
  const bool packed = replay && !positions;
  const int nt = std::min(packed ? 5 : 8, omp_thread_count(threads, plan.size()));
  ParallelFileReader reader(join_path(path, "data.bin"), nt);
  if (replay && (nc > 8000000 || !std::is_sorted(cols.begin(), cols.end())))
    return List::create();
  IntegerVector blocks(plan.size() + 1);
  for (std::size_t b = 0; b < plan.size(); ++b)
    blocks[b + 1] = blocks[b] + plan[b].cols.size();
  IntegerMatrix slices(8, replay ? nc : 0);
  int* spans = slices.begin();
  IntegerMatrix counts(nr, plan.size()), offsets(nr + 1, plan.size());
  int* cp = counts.begin();
  int* op = offsets.begin();
  for (std::size_t base = 0; base < plan.size(); base += nt * 4) {
    Rcpp::checkUserInterrupt();
    thismatrix_parallel::parallel_for_dynamic(
        std::min<std::size_t>(plan.size() - base, nt * 4), nt,
        [&](int tid, std::size_t k) {
      const std::size_t id = base + k;
      const auto& sel = plan[id];
      DecodedBlockCompact b;
      std::vector<uint8_t> ri, rv;
      decode_block_compact(*meta, reader, sel.block_id, ri, rv, b, tid, sel.max_col);
      if (packed) {
        std::vector<uint8_t>().swap(ri);
        std::vector<uint8_t>().swap(rv);
      }
      int* freq = cp + id * nr;
      int* end = op + id * (nr + 1);
      std::vector<int> cursor(nr);
      auto visit = [&](auto emit) {
        for (const auto& col : sel.cols) {
          for (uint32_t q = b.col_ptr[col.first]; q < b.col_ptr[col.first + 1]; ++q) {
            const int row = rp.identity ? static_cast<int>(b.row_idx[q]) : rp.single_map[b.row_idx[q]];
            if (row >= 0 && b.val_u32[q]) emit(row, col.second, b.val_u32[q]);
          }
        }
      };
      visit([&](int r, int, uint32_t) { ++freq[r]; });
      std::size_t total = 0;
      for (int r = 0; r < nr; ++r) {
        cursor[r] = total;
        total += freq[r];
      }
      if (total > 64000000) throw std::runtime_error("Too many selected entries in one block");
      std::vector<uint32_t> value(total), cell(positions ? total : 0);
      std::vector<uint16_t> local(packed ? total : 0);
      const int first_col = sel.cols.front().second;
      visit([&](int r, int c, uint32_t v) {
        const int j = cursor[r]++;
        value[j] = v;
        if (positions) cell[j] = c;
        if (packed) local[j] = static_cast<uint16_t>(c - first_col);
        if (replay) ++spans[8 * c + (8 * r / nr)];
      });
      if (packed) b = DecodedBlockCompact();
      std::unique_ptr<uint8_t[]> bytes(new uint8_t[1 + total * (packed ? 11 : positions ? 10 : 5)]);
      uint8_t* dst = bytes.get();
      for (int r = 0, j = 0; r < nr; ++r) {
        if (packed && freq[r]) {
          if (freq[r] > static_cast<int>(sel.cols.size()))
            throw std::runtime_error("Invalid row frequency");
          PackedWriter writer{dst};
          const unsigned width = bit_order(sel.cols.size() / freq[r]);
          for (int k = j; k < cursor[r]; ++k) writer.count(value[k]);
          uint32_t next = 0;
          for (; j < cursor[r]; ++j) {
            if (local[j] < next) throw std::runtime_error("Unordered replay columns");
            const uint32_t gap = local[j] - next;
            writer.unary(gap >> width);
            writer.put(gap & ((1U << width) - 1), width);
            next = local[j] + 1U;
          }
          if (writer.used) *writer.dst++ = static_cast<uint8_t>(writer.bits);
          dst = writer.dst;
          end[r + 1] = static_cast<int>(dst - bytes.get());
          continue;
        }
        uint32_t prev = 0;
        for (; j < cursor[r]; ++j) {
          if (replay) {
            encode_varint32_ptr(((cell[j] - prev) << 1) | (value[j] != 1), dst);
            prev = cell[j];
            if (value[j] == 1) continue;
          } else if (positions) {
            encode_varint32_ptr(cell[j] - prev, dst);
            prev = cell[j];
          }
          encode_varint32_ptr(value[j], dst);
        }
        end[r + 1] = static_cast<int>(dst - bytes.get());
      }
      std::ofstream out(join_path(dir, std::to_string(id)), std::ios::binary);
      out.write(reinterpret_cast<const char*>(bytes.get()), dst - bytes.get());
      out.close();
      if (!out) throw std::runtime_error("Cannot write temporary count block");
    });
  }
  return List::create(Named("count") = counts, Named("offset") = offsets,
                      Named("nc") = nc, Named("positions") = positions,
                      Named("blocks") = blocks, Named("slices") = slices,
                      Named("replay") = replay);
}

static List read_band(List index, std::string dir, int first, int last,
                      NumericVector scale, int threads) {
  IntegerMatrix counts = index["count"], offsets = index["offset"];
  const int nr = counts.nrow(), nb = counts.ncol(), nc = as<int>(index["nc"]);
  const bool positions = as<bool>(index["positions"]);
  const bool replay = as<bool>(index["replay"]);
  if (first < 1 || last < first || last > nr || offsets.nrow() != nr + 1 ||
      offsets.ncol() != nb || (positions && scale.size() != nc))
    stop("Invalid count band");
  --first;
  const int n = last - first;
  const int* cp = counts.begin();
  const int* op = offsets.begin();
  const double* sp = scale.begin();
  IntegerVector ptr(n + 1);
  std::vector<int> starts(static_cast<std::size_t>(n) * nb);
  int total = 0;
  for (int r = 0; r < n; ++r) {
    for (int b = 0; b < nb; ++b) {
      const int len = cp[b * nr + first + r];
      if (len < 0 || len > INT_MAX - total) stop("Count band exceeds integer limit");
      starts[b * n + r] = total;
      total += len;
    }
    ptr[r + 1] = total;
  }
  NumericVector values(no_init(total));
  IntegerVector cells(no_init(positions ? total : 0));
  double* x = values.begin();
  int* ids = cells.begin();
  const int nt = omp_thread_count(threads, nb);
  thismatrix_parallel::parallel_for_dynamic(nb, nt, [&](int, std::size_t b) {
    const int* off = op + b * (nr + 1) + first;
    if (off[0] < 0 || !std::is_sorted(off, off + n + 1))
      throw std::runtime_error("Invalid count offsets");
    const int size = off[n] - off[0];
    std::vector<uint8_t> bytes(size + 1U);
    std::ifstream in(join_path(dir, std::to_string(b)), std::ios::binary);
    in.seekg(off[0]);
    in.read(reinterpret_cast<char*>(bytes.data()), size);
    if (!in) throw std::runtime_error("Incomplete temporary count block");
    const uint8_t* src = bytes.data();
    const uint8_t* limit = src + size;
    for (int r = 0; r < n; ++r) {
      int j = starts[b * n + r];
      const int end = j + cp[b * nr + first + r];
      if (replay && !positions) {
        const uint8_t* row_end = bytes.data() + (off[r + 1] - off[0]);
        PackedReader reader{src, row_end};
        for (; j < end; ++j) x[j] = reader.count();
        src = row_end;
        continue;
      }
      uint32_t cell = 0;
      for (; j < end; ++j) {
        bool unit = false;
        if (positions || replay) {
          const uint32_t code = decode_varint32(src, limit);
          const uint32_t delta = replay ? code >> 1 : code;
          unit = replay && !(code & 1U);
          if (delta >= static_cast<uint32_t>(nc) - cell)
            throw std::runtime_error("Invalid temporary cell index");
          cell += delta;
          if (positions) ids[j] = cell;
        }
        const uint32_t value = unit ? 1 : decode_varint32(src, limit);
        x[j] = positions ? std::log1p(value * sp[cell]) : value;
      }
    }
    if (src != limit) throw std::runtime_error("Excess temporary count data");
  });
  return List::create(Named("p") = ptr, Named("x") = values, Named("i") = cells);
}

static S4 replay_block(List index, std::string dir, int block, NumericVector scale,
                       int threads) {
  IntegerVector blocks = index["blocks"];
  IntegerMatrix slices = index["slices"], offsets = index["offset"];
  IntegerMatrix counts = index["count"];
  const int nr = offsets.nrow() - 1;
  const bool normalized = as<bool>(index["positions"]);
  if (!as<bool>(index["replay"]) || nr <= 0 || nr > 64000000 ||
      block < 1 || block > offsets.ncol() || blocks.size() != offsets.ncol() + 1 ||
      counts.nrow() != nr || counts.ncol() != offsets.ncol() ||
      slices.nrow() != 8 || slices.ncol() > 8000000 ||
      (normalized && scale.size() != slices.ncol())) stop("Invalid replay index");
  const int first = blocks[block - 1], last = blocks[block];
  if (first < 0 || last <= first || last > slices.ncol()) stop("Invalid replay columns");
  const int nc = last - first;
  const int* off = offsets.begin() + static_cast<std::size_t>(block - 1) * (nr + 1);
  const int* freq = counts.begin() + static_cast<std::size_t>(block - 1) * nr;
  const int size = off[nr];
  if (off[0] != 0 || size < 0 || size > 704000000 ||
      !std::is_sorted(off, off + nr + 1)) stop("Invalid replay offsets");
  std::vector<uint8_t> bytes(size + 1U);
  std::ifstream in(join_path(dir, std::to_string(block - 1)), std::ios::binary);
  in.read(reinterpret_cast<char*>(bytes.data()), size);
  if (!in || in.peek() != EOF) stop("Invalid temporary count block length");
  IntegerVector p(nc + 1);
  std::vector<int> cursor(8 * nc), end(8 * nc);
  int total = 0;
  for (int c = 0; c < nc; ++c) {
    for (int t = 0; t < 8; ++t) {
      const int len = slices(t, first + c);
      if (len < 0 || len > 64000000 - total) stop("Invalid replay size");
      cursor[t * nc + c] = total;
      total += len;
      end[t * nc + c] = total;
    }
    p[c + 1] = total;
  }
  IntegerVector rows(no_init(total));
  NumericVector values(no_init(total));
  const double* sp = scale.begin();
  int* ri = rows.begin();
  double* xp = values.begin();
  thismatrix_parallel::parallel_for_dynamic(8, omp_thread_count(threads, 8),
      [&](int, std::size_t t) {
    int* next = cursor.data() + t * nc;
    const int* bound = end.data() + t * nc;
    const int r0 = (t * nr + 7) / 8, r1 = ((t + 1) * nr + 7) / 8;
    std::vector<uint32_t> row;
    for (int r = r0; r < r1; ++r) {
      const uint8_t* src = bytes.data() + off[r];
      const uint8_t* limit = bytes.data() + off[r + 1];
      if (!normalized) {
        const int n = freq[r];
        if (n < 0 || n > nc || (n == 0 && src != limit))
          throw std::runtime_error("Invalid replay frequency");
        if (!n) continue;
        const unsigned width = bit_order(nc / n);
        PackedReader reader{src, limit};
        row.resize(n);
        for (int k = 0; k < n; ++k) row[k] = reader.count();
        unsigned c = 0;
        for (int k = 0; k < n; ++k) {
          const unsigned high = reader.unary(nc >> width);
          c += (high << width) | reader.get(width);
          if (c >= static_cast<unsigned>(nc) || next[c] >= bound[c])
            throw std::runtime_error("Invalid packed replay cell");
          const int j = next[c]++;
          ri[j] = r;
          xp[j] = row[k];
          ++c;
        }
        if (reader.src != limit || reader.bits) throw std::runtime_error("Excess packed data");
        continue;
      }
      uint32_t cell = 0;
      while (src < limit) {
        const uint32_t code = decode_varint32(src, limit);
        cell += code >> 1;
        if (cell < static_cast<uint32_t>(first) || cell >= static_cast<uint32_t>(last))
          throw std::runtime_error("Invalid replay cell");
        const int c = cell - first;
        if (next[c] >= bound[c]) throw std::runtime_error("Excess replay entries");
        const int j = next[c]++;
        const uint32_t v = code & 1U ? decode_varint32(src, limit) : 1;
        if (!v) throw std::runtime_error("Invalid replay count");
        ri[j] = r;
        xp[j] = normalized ? std::log1p(v * sp[cell]) : v;
      }
    }
    if (!std::equal(next, next + nc, bound)) throw std::runtime_error("Incomplete replay");
  });
  S4 out("dgCMatrix");
  out.slot("Dim") = IntegerVector::create(nr, nc);
  out.slot("i") = rows;
  out.slot("p") = p;
  out.slot("x") = values;
  return out;
}

static NumericMatrix test_band(List data, IntegerVector groups, double cutoff,
                               bool linear, int reference, int threads) {
  IntegerVector p = data["p"], cells = data["i"];
  NumericVector values = data["x"];
  if (!p.size() || cells.size() != values.size() || p[0] != 0 ||
      p[p.size() - 1] != values.size() || !std::is_sorted(p.begin(), p.end()))
    stop("Invalid rank band");
  int sizes[2] = {};
  for (int g : groups) {
    if (g < -1 || g > 1) stop("Invalid rank group");
    if (g >= 0) ++sizes[g];
  }
  const int n = p.size() - 1;
  NumericMatrix out(n, 6);
  const int* ptr = p.begin();
  const int* gp = groups.begin();
  const int* ids = cells.begin();
  const int nc = groups.size();
  const double* xp = values.begin();
  double* dst = out.begin();
  thismatrix_parallel::parallel_for_dynamic(n, omp_thread_count(threads, n),
      [&](int, std::size_t r) {
    std::vector<double> v;
    v.reserve(ptr[r + 1] - ptr[r]);
    int zero[2] = {sizes[0], sizes[1]};
    double sums[2] = {};
    std::vector<int> order;
    if (!std::is_sorted(ids + ptr[r], ids + ptr[r + 1])) {
      order.resize(ptr[r + 1] - ptr[r]);
      std::iota(order.begin(), order.end(), ptr[r]);
      std::sort(order.begin(), order.end(), [&](int a, int b) { return ids[a] < ids[b]; });
    }
    for (int k = ptr[r]; k < ptr[r + 1]; ++k) {
      const int j = order.empty() ? k : order[k - ptr[r]];
      const int c = ids[j];
      if (c < 0 || c >= nc) throw std::runtime_error("Invalid rank column");
      const int g = gp[c];
      const double x = xp[j];
      if (g < 0 || x <= cutoff || x == 0.0) continue;
      --zero[g];
      sums[g] += linear ? std::expm1(x) : x;
      v.push_back(g ? -x : x);
    }
    std::sort(v.begin(), v.end(), [](double a, double b) {
      return std::abs(a) < std::abs(b);
    });
    double rank[2] = {}, seen = 0, ties = 0;
    auto add = [&](int a, int b) {
      const double t = a + b;
      const double mid = seen + (t + 1) * 0.5;
      rank[0] += mid * a;
      rank[1] += mid * b;
      if (t > 1) ties += t * (t + 1) * (t - 1);
      seen += t;
    };
    add(zero[0], zero[1]);
    for (std::size_t i = 0; i < v.size();) {
      const double x = std::abs(v[i]);
      int a = 0, b = 0;
      do { if (v[i++] > 0) ++a; else ++b; } while (i < v.size() && std::abs(v[i]) == x);
      add(a, b);
    }
    for (int g = 0; g < 2; ++g) {
      dst[r + n * g] = thismatrix_wilcox::wilcox_p_from_ranks(
          rank[g], ties, sizes[g], sizes[1 - g], reference);
      dst[r + n * (g + 2)] = sums[g];
      dst[r + n * (g + 4)] = sizes[g] - zero[g];
    }
  });
  return out;
}
}

RCPP_MODULE(count_ranks) {
  Rcpp::function("stage", &ordered_counts::stage);
  Rcpp::function("replay", &ordered_counts::replay_block);
  Rcpp::function("read_band", &ordered_counts::read_band);
  Rcpp::function("test_band", &ordered_counts::test_band);
  Rcpp::function("distribution", &count_ranks::distribution);
}

// [[Rcpp::export]]
NumericMatrix disk_wilcox_markers_impl(
    std::string path, IntegerVector row_idx, IntegerVector col_idx,
    int transform_code, NumericVector col_scale, IntegerVector group_idx,
    int n_groups, IntegerVector target_rows, int reference = 3,
    int band_rows = 0, int n_threads = 0, double min_expression = -1.0) {
  auto meta_ptr = thismatrix_disk::get_disk_meta(path);
  const thismatrix_disk::DiskMeta& meta = *meta_ptr;
  thismatrix_disk::RowProjection rp =
      thismatrix_disk::build_row_projection(meta.hdr.nrow, row_idx);
  int view_ncol = 0;
  auto plan = thismatrix_disk::build_block_col_plan(meta, col_idx, view_ncol);
  if (transform_code && col_scale.size() != view_ncol) {
    throw std::runtime_error(
        "disk_wilcox_markers_impl: col_scale length mismatch");
  }
  if (n_groups < 2 || group_idx.size() != view_ncol) {
    throw std::runtime_error(
        "disk_wilcox_markers_impl: invalid group_idx or n_groups");
  }
  const int n_targets = static_cast<int>(target_rows.size());
  NumericMatrix p_mat(n_targets, n_groups);
  std::fill(p_mat.begin(), p_mat.end(), 1.0);
  if (n_targets == 0 || view_ncol == 0 || plan.empty() || rp.view_nrow == 0)
    return p_mat;

  const int* gp = INTEGER(group_idx);
  std::vector<int> group_sizes(static_cast<std::size_t>(n_groups), 0);
  int n_total = 0;
  for (int c = 0; c < view_ncol; ++c) {
    const int g = gp[c];
    if (g == -1) continue;
    if (g == NA_INTEGER || g < 0 || g >= n_groups) {
      throw std::runtime_error(
          "disk_wilcox_markers_impl: group_idx out of range");
    }
    ++group_sizes[static_cast<std::size_t>(g)];
    ++n_total;
  }
  if (n_total <= 1) return p_mat;

  struct TargetItem {
    int vr;
    uint32_t base_row;
    uint64_t est_nnz;
    std::vector<int> orig_pos;
  };

  const bool exact_nonneg_stats =
      meta.hdr.has_stats && meta.hdr.dtype == thismatrix_disk::kDtypeUint32;
  thismatrix_disk::CachedStats cached_st;
  const bool have_stats = meta.hdr.has_stats;
  if (have_stats) {
    cached_st = thismatrix_disk::load_cached_stats(meta);
  }
  const double col_ratio =
      meta.hdr.ncol > 0 ? std::min(1.0, static_cast<double>(n_total) /
                                            static_cast<double>(meta.hdr.ncol))
                        : 1.0;
  const uint64_t avg_nnz_u64 = static_cast<uint64_t>(
      std::max(1.0, meta.hdr.nrow > 0 ? (static_cast<double>(meta.hdr.nnz) /
                                         static_cast<double>(meta.hdr.nrow)) *
                                            col_ratio
                                      : 1.0));

  std::vector<int> vr_to_item(static_cast<std::size_t>(rp.view_nrow), -1);
  std::vector<TargetItem> items;
  items.reserve(static_cast<std::size_t>(n_targets));
  for (int t = 0; t < n_targets; ++t) {
    const int tr = target_rows[t];
    if (tr == NA_INTEGER || tr < 1 || tr > rp.view_nrow) {
      throw std::runtime_error(
          "disk_wilcox_markers_impl: target_rows out of bounds");
    }
    const int vr = tr - 1;
    int idx_item = vr_to_item[static_cast<std::size_t>(vr)];
    if (idx_item < 0) {
      const uint32_t br = rp.identity ? static_cast<uint32_t>(vr)
                                      : static_cast<uint32_t>(row_idx[vr] - 1);
      uint64_t est = avg_nnz_u64;
      if (exact_nonneg_stats && br < cached_st.row_pos_nnz.size()) {
        const uint64_t full_r = cached_st.row_pos_nnz[br];
        if (full_r == 0 && reference != 4) continue;
        if (static_cast<uint64_t>(n_total) == meta.hdr.ncol) {
          est = full_r;
        } else {
          const uint64_t scaled =
              static_cast<uint64_t>(
                  std::ceil(static_cast<double>(full_r) * col_ratio * 1.1)) +
              16ULL;
          est = std::min<uint64_t>(
              full_r,
              std::min<uint64_t>(static_cast<uint64_t>(n_total), scaled));
        }
      } else if (have_stats && br < cached_st.row_pos_nnz.size()) {
        const uint64_t full_r = cached_st.row_pos_nnz[br];
        const uint64_t scaled =
            static_cast<uint64_t>(
                std::ceil(static_cast<double>(full_r) * col_ratio * 1.1)) +
            16ULL;
        est = std::min<uint64_t>(static_cast<uint64_t>(n_total),
                                 std::max<uint64_t>(avg_nnz_u64, scaled));
      } else {
        est = std::min<uint64_t>(static_cast<uint64_t>(n_total), avg_nnz_u64);
      }
      idx_item = static_cast<int>(items.size());
      vr_to_item[static_cast<std::size_t>(vr)] = idx_item;
      TargetItem it;
      it.vr = vr;
      it.base_row = br;
      it.est_nnz = est;
      it.orig_pos.push_back(t);
      items.push_back(std::move(it));
    } else {
      items[static_cast<std::size_t>(idx_item)].orig_pos.push_back(t);
    }
  }
  if (items.empty()) return p_mat;

  if (!band_rows && reference == 0 && n_groups == 2 &&
      transform_code == thismatrix_disk::kTransformNone && !rp.has_duplicates &&
      meta.hdr.dtype == thismatrix_disk::kDtypeUint32) {
    std::vector<int> map(meta.hdr.nrow, -1);
    for (std::size_t i = 0; i < items.size(); ++i) map[items[i].base_row] = i;
    std::vector<count_ranks::Row> counts(items.size());
    if (count_ranks::collect(meta, plan, map, gp, min_expression, n_threads, counts)) {
      const bool summarize = min_expression >= 0.0;
      NumericMatrix stats(summarize ? n_targets : 0, 4);
      for (std::size_t i = 0; i < items.size(); ++i) {
        count_ranks::Pair zeros{{static_cast<uint32_t>(group_sizes[0]),
                                 static_cast<uint32_t>(group_sizes[1])}};
        double sums[2] = {};
        for (const auto& kv : counts[i]) {
          sums[0] += static_cast<double>(kv.first) * kv.second[0];
          sums[1] += static_cast<double>(kv.first) * kv.second[1];
          zeros[0] -= kv.second[0];
          zeros[1] -= kv.second[1];
        }
        double rank[2] = {};
        double ties = 0, seen = 0;
        auto accumulate = [&](const count_ranks::Pair& p) {
          const double t = p[0] + p[1];
          const double avg = seen + (t + 1.0) * 0.5;
          rank[0] += p[0] * avg;
          rank[1] += p[1] * avg;
          if (t > 1) ties += t * (t + 1.0) * (t - 1.0);
          seen += t;
        };
        accumulate(zeros);
        for (const auto& kv : counts[i]) accumulate(kv.second);
        for (int g = 0; g < 2; ++g) {
          const double p = thismatrix_wilcox::wilcox_p_from_ranks(
              rank[g], ties, group_sizes[g], group_sizes[1 - g], reference);
          for (int target : items[i].orig_pos) {
            p_mat(target, g) = p;
            if (summarize) {
              stats(target, g) = sums[g];
              stats(target, g + 2) = group_sizes[g] - zeros[g];
            }
          }
        }
      }
      if (summarize) p_mat.attr("count_stats") = stats;
      return p_mat;
    }
  }

  std::sort(items.begin(), items.end(),
            [](const TargetItem& a, const TargetItem& b) {
              if (a.base_row != b.base_row) return a.base_row < b.base_row;
              return a.vr < b.vr;
            });

  std::vector<std::pair<std::size_t, std::size_t>> bands;
  const std::size_t n_items = items.size();
  if (band_rows > 0) {
    const std::size_t step = static_cast<std::size_t>(band_rows);
    for (std::size_t s = 0; s < n_items; s += step) {
      bands.emplace_back(s, std::min(n_items, s + step));
    }
  } else {
    constexpr uint64_t kMaxBandEntries = 48000000ULL;
    std::size_t s = 0;
    while (s < n_items) {
      std::size_t e = s;
      uint64_t acc = 0;
      while (e < n_items) {
        const uint64_t w = items[e].est_nnz;
        if (e > s && acc + w > kMaxBandEntries) break;
        acc += w;
        ++e;
      }
      bands.emplace_back(s, e);
      s = e;
    }
  }

  const int threads = omp_thread_count(
      n_threads, static_cast<int>(std::max<std::size_t>(n_items, plan.size())));
  const thismatrix_disk::EntryTransform entry_value(transform_code, col_scale, meta.hdr.nrow);
  const double* cscale_p = col_scale.size() > 0 ? REAL(col_scale) : nullptr;
  thismatrix_disk::ParallelFileReader reader(
      thismatrix_disk::join_path(path, "data.bin"), threads);
  const std::size_t bb = std::max<std::size_t>(
      1, std::min<std::size_t>(
             plan.size(),
             std::max<std::size_t>(
                 static_cast<std::size_t>(threads),
                 8192U / std::max<uint32_t>(1U, meta.hdr.block_cols))));
  std::vector<thismatrix_disk::DecodedBlockCompact> decoded(bb);
  std::vector<std::vector<uint8_t>> raw_idx_buf(
      static_cast<std::size_t>(threads));
  std::vector<std::vector<uint8_t>> raw_val_buf(
      static_cast<std::size_t>(threads));
  std::vector<int> vr_to_local(static_cast<std::size_t>(rp.view_nrow), -1);
  double* p_ptr = REAL(p_mat);

  for (const auto& brange : bands) {
    Rcpp::checkUserInterrupt();
    const std::size_t b0 = brange.first;
    const std::size_t b1 = brange.second;
    const int n_u = static_cast<int>(b1 - b0);
    std::vector<std::vector<thismatrix_wilcox::ValGrp>> buckets(
        static_cast<std::size_t>(n_u));
    std::vector<uint64_t> pref(static_cast<std::size_t>(n_u) + 1, 0);
    for (int u = 0; u < n_u; ++u) {
      const auto& it = items[b0 + static_cast<std::size_t>(u)];
      vr_to_local[static_cast<std::size_t>(it.vr)] = u;
      if (it.est_nnz > 0) {
        buckets[static_cast<std::size_t>(u)].reserve(
            static_cast<std::size_t>(it.est_nnz));
      }
      pref[static_cast<std::size_t>(u) + 1] =
          pref[static_cast<std::size_t>(u)] +
          std::max<uint64_t>(1ULL, it.est_nnz);
    }
    const int w_thr = std::min<int>(threads, n_u);
    const uint64_t tot_w = pref[static_cast<std::size_t>(n_u)];

    for (std::size_t p0 = 0; p0 < plan.size(); p0 += bb) {
      Rcpp::checkUserInterrupt();
      const std::size_t cnt = std::min(bb, plan.size() - p0);
      const int io_thr = omp_thread_count(n_threads, static_cast<int>(cnt));
      thismatrix_parallel::parallel_for_dynamic(
          cnt, io_thr, [&](int tid, std::size_t bi) {
            const std::size_t ut = static_cast<std::size_t>(tid);
            thismatrix_disk::decode_block_compact(
                meta, reader, plan[p0 + bi].block_id, raw_idx_buf[ut],
                raw_val_buf[ut], decoded[bi], tid, plan[p0 + bi].max_col);
          });

      std::vector<std::tuple<std::size_t, uint32_t, int, int>> batch_cols;
      for (std::size_t bi = 0; bi < cnt; ++bi) {
        for (const auto& pc : plan[p0 + bi].cols) {
          const int g = gp[pc.second];
          if (g >= 0) batch_cols.emplace_back(bi, pc.first, pc.second, g);
        }
      }
      const std::size_t nb_cols = batch_cols.size();
      thismatrix_parallel::parallel_regions(w_thr, [&](int tid, int nth) {
        const int loc_lo =
            (tid == 0)
                ? 0
                : static_cast<int>(
                      std::lower_bound(pref.begin(), pref.end(),
                                       (static_cast<uint64_t>(tid) * tot_w) /
                                           static_cast<uint64_t>(nth)) -
                      pref.begin());
        const int loc_hi =
            (tid + 1 >= nth)
                ? n_u
                : static_cast<int>(
                      std::lower_bound(
                          pref.begin(), pref.end(),
                          (static_cast<uint64_t>(tid + 1) * tot_w) /
                              static_cast<uint64_t>(nth)) -
                      pref.begin());
        if (loc_lo >= loc_hi) return;
        const uint32_t thr_br_lo =
            items[b0 + static_cast<std::size_t>(loc_lo)].base_row;
        const uint32_t thr_br_hi =
            items[b0 + static_cast<std::size_t>(loc_hi - 1)].base_row + 1U;
        for (std::size_t ci = 0; ci < nb_cols; ++ci) {
          const auto& blk = decoded[std::get<0>(batch_cols[ci])];
          const uint32_t lc = std::get<1>(batch_cols[ci]);
          const int out_c = std::get<2>(batch_cols[ci]);
          const int g = std::get<3>(batch_cols[ci]);
          const double cs = cscale_p ? cscale_p[out_c] : 1.0;
          uint32_t kb = blk.col_ptr[lc];
          uint32_t ke = blk.col_ptr[lc + 1];
          thismatrix_disk::find_row_band_u32(blk.row_idx.data(), kb, ke,
                                             thr_br_lo, thr_br_hi, kb, ke);
          if (kb >= ke) continue;
          if (rp.identity) {
            for (uint32_t q = kb; q < ke; ++q) {
              const int loc = vr_to_local[blk.row_idx[q]];
              if (loc < loc_lo || loc >= loc_hi) continue;
              const double v = entry_value(blk.val_at(q), cs, blk.row_idx[q]);
              if (min_expression >= 0.0 && (!std::isfinite(v) || v <= min_expression)) continue;
              if (v == 0.0 && reference != 4) continue;
              buckets[static_cast<std::size_t>(loc)].push_back(
                  thismatrix_wilcox::ValGrp{
                      reference == 4 ? static_cast<float>(v) : v,
                      static_cast<int32_t>(g)});
            }
          } else if (!rp.has_duplicates) {
            for (uint32_t q = kb; q < ke; ++q) {
              const int vr = rp.single_map[blk.row_idx[q]];
              if (vr < 0) continue;
              const int loc = vr_to_local[static_cast<std::size_t>(vr)];
              if (loc < loc_lo || loc >= loc_hi) continue;
              const double v = entry_value(blk.val_at(q), cs, blk.row_idx[q]);
              if (min_expression >= 0.0 && (!std::isfinite(v) || v <= min_expression)) continue;
              if (v == 0.0 && reference != 4) continue;
              buckets[static_cast<std::size_t>(loc)].push_back(
                  thismatrix_wilcox::ValGrp{
                      reference == 4 ? static_cast<float>(v) : v,
                      static_cast<int32_t>(g)});
            }
          } else {
            for (uint32_t q = kb; q < ke; ++q) {
              const auto& vlist = rp.multi_map[blk.row_idx[q]];
              if (vlist.empty()) continue;
              const double v = entry_value(blk.val_at(q), cs, blk.row_idx[q]);
              if (min_expression >= 0.0 && (!std::isfinite(v) || v <= min_expression)) continue;
              if (v == 0.0 && reference != 4) continue;
              for (int vr : vlist) {
                const int loc = vr_to_local[static_cast<std::size_t>(vr)];
                if (loc < loc_lo || loc >= loc_hi) continue;
                buckets[static_cast<std::size_t>(loc)].push_back(
                    thismatrix_wilcox::ValGrp{
                      reference == 4 ? static_cast<float>(v) : v,
                      static_cast<int32_t>(g)});
              }
            }
          }
        }
      });
    }

    std::vector<double> band_p(
        static_cast<std::size_t>(n_u) * static_cast<std::size_t>(n_groups),
        1.0);
    const int s_thr = std::min<int>(threads, n_u);
    thismatrix_parallel::parallel_for_dynamic(
        static_cast<std::size_t>(n_u), s_thr, [&](int, std::size_t u) {
          auto& vec = buckets[u];
          std::sort(
              vec.begin(), vec.end(),
              [](const thismatrix_wilcox::ValGrp& a,
                 const thismatrix_wilcox::ValGrp& b) { return a.val < b.val; });
          std::vector<int> nz_g(static_cast<std::size_t>(n_groups), 0);
          for (const auto& e : vec) ++nz_g[static_cast<std::size_t>(e.grp)];
          std::vector<int> zero_g(static_cast<std::size_t>(n_groups), 0);
          int zero_tot = 0;
          for (int g = 0; g < n_groups; ++g) {
            zero_g[static_cast<std::size_t>(g)] =
                group_sizes[static_cast<std::size_t>(g)] -
                nz_g[static_cast<std::size_t>(g)];
            zero_tot += zero_g[static_cast<std::size_t>(g)];
          }
          std::vector<double> rank_sum(static_cast<std::size_t>(n_groups), 0.0);
          std::vector<int> tie_g(static_cast<std::size_t>(n_groups), 0);
          double tie_adjust_num = 0.0;
          int seen = 0;
          bool insert_zero = (zero_tot > 0);
          auto add_zero_block = [&]() {
            if (zero_tot <= 0) return;
            const double avg_rank = (static_cast<double>(seen + 1) +
                                     static_cast<double>(seen + zero_tot)) *
                                    0.5;
            for (int g = 0; g < n_groups; ++g) {
              if (zero_g[static_cast<std::size_t>(g)] > 0) {
                rank_sum[static_cast<std::size_t>(g)] +=
                    avg_rank *
                    static_cast<double>(zero_g[static_cast<std::size_t>(g)]);
              }
            }
            if (zero_tot > 1) {
              const double t = static_cast<double>(zero_tot);
              tie_adjust_num += t * (t + 1.0) * (t - 1.0);
            }
            seen += zero_tot;
          };

          const std::size_t m = vec.size();
          std::size_t i = 0;
          while (i < m) {
            const double v = vec[i].val;
            if (insert_zero && (reference == 4 || v > 0.0)) {
              add_zero_block();
              insert_zero = false;
            }
            std::size_t j = i + 1;
            while (j < m && vec[j].val == v) ++j;
            const int tie_n = static_cast<int>(j - i);
            const double avg_rank = (static_cast<double>(seen + 1) +
                                     static_cast<double>(seen + tie_n)) *
                                    0.5;
            if (tie_n == 1) {
              rank_sum[static_cast<std::size_t>(vec[i].grp)] += avg_rank;
            } else {
              for (std::size_t q = i; q < j; ++q)
                ++tie_g[static_cast<std::size_t>(vec[q].grp)];
              for (std::size_t q = i; q < j; ++q) {
                const int g = vec[q].grp;
                const int c = tie_g[static_cast<std::size_t>(g)];
                if (c > 0) {
                  rank_sum[static_cast<std::size_t>(g)] +=
                      avg_rank * static_cast<double>(c);
                  tie_g[static_cast<std::size_t>(g)] = 0;
                }
              }
              if (reference != 4 || j < m) {
                const double t = static_cast<double>(tie_n);
                tie_adjust_num += t * (t + 1.0) * (t - 1.0);
              }
            }
            seen += tie_n;
            i = j;
          }
          if (insert_zero) add_zero_block();

          for (int g = 0; g < n_groups; ++g) {
            const int n1 = group_sizes[static_cast<std::size_t>(g)];
            const int n2 = n_total - n1;
            band_p[u * static_cast<std::size_t>(n_groups) +
                   static_cast<std::size_t>(g)] =
                thismatrix_wilcox::wilcox_p_from_ranks(
                    rank_sum[static_cast<std::size_t>(g)], tie_adjust_num, n1,
                    n2, reference);
          }
          std::vector<thismatrix_wilcox::ValGrp>().swap(vec);
        });

    for (int u = 0; u < n_u; ++u) {
      const auto& it = items[b0 + static_cast<std::size_t>(u)];
      for (int orig_t : it.orig_pos) {
        for (int g = 0; g < n_groups; ++g) {
          p_ptr[static_cast<std::size_t>(g) *
                    static_cast<std::size_t>(n_targets) +
                static_cast<std::size_t>(orig_t)] =
              band_p[static_cast<std::size_t>(u) *
                         static_cast<std::size_t>(n_groups) +
                     static_cast<std::size_t>(g)];
        }
      }
      vr_to_local[static_cast<std::size_t>(it.vr)] = -1;
    }
  }

  return p_mat;
}

namespace thismatrix_mtx {

class LineScanner {
 public:
  explicit LineScanner(const std::string& path)
      : fp_(std::fopen(path.c_str(), "rb"), &std::fclose) {
    if (!fp_)
      throw std::runtime_error("DiskMatrix MTX import: failed to open " + path);
    buf_.resize(1ULL << 20);
  }

  bool next_line(std::string& out) {
    out.clear();
    while (true) {
      if (pos_ < len_) {
        const char* start = buf_.data() + pos_;
        const std::size_t rem = len_ - pos_;
        const char* nl =
            static_cast<const char*>(std::memchr(start, '\n', rem));
        if (nl != nullptr) {
          out.append(start, static_cast<std::size_t>(nl - start));
          pos_ = static_cast<std::size_t>((nl - buf_.data()) + 1);
          if (!out.empty() && out.back() == '\r') out.pop_back();
          return true;
        }
        out.append(start, rem);
        pos_ = len_;
      }
      len_ = std::fread(buf_.data(), 1, buf_.size(), fp_.get());
      pos_ = 0;
      if (len_ == 0) {
        if (!out.empty()) {
          if (out.back() == '\r') out.pop_back();
          return true;
        }
        return false;
      }
    }
  }

  void rewind_to(int64_t offset) {
    if (!thismatrix_disk::file_seek64(fp_.get(), offset, SEEK_SET)) {
      throw std::runtime_error("DiskMatrix MTX import: rewind failed");
    }
    pos_ = 0;
    len_ = 0;
  }

  int64_t tell_pos() const {
    const int64_t raw = thismatrix_disk::file_tell64(fp_.get());
    return raw - static_cast<int64_t>(len_ - pos_);
  }

 private:
  thismatrix_disk::File fp_;
  std::vector<char> buf_;
  std::size_t pos_ = 0;
  std::size_t len_ = 0;
};

inline bool parse_mtx_entry(const char* s, bool is_pattern, int nrow, int ncol,
                            int& r0, int& c0, double& val) {
  while (*s == ' ' || *s == '\t') ++s;
  if (*s == '\0' || *s == '%') return false;
  errno = 0;
  char* e1 = nullptr;
  const long long rv = std::strtoll(s, &e1, 10);
  if (e1 == s || errno == ERANGE || (*e1 != ' ' && *e1 != '\t')) {
    throw std::runtime_error("DiskMatrix MTX import: invalid row index");
  }
  errno = 0;
  char* e2 = nullptr;
  const long long cv = std::strtoll(e1, &e2, 10);
  if (e2 == e1 || errno == ERANGE) {
    throw std::runtime_error("DiskMatrix MTX import: invalid column index");
  }
  const char* tail = e2;
  if (is_pattern) {
    val = 1.0;
  } else {
    if (*e2 != ' ' && *e2 != '\t') {
      throw std::runtime_error("DiskMatrix MTX import: invalid column index");
    }
    errno = 0;
    char* e3 = nullptr;
    val = std::strtod(e2, &e3);
    if (e3 == e2 || errno == ERANGE || !std::isfinite(val)) {
      throw std::runtime_error("DiskMatrix MTX import: invalid matrix value");
    }
    tail = e3;
  }
  while (*tail == ' ' || *tail == '\t') ++tail;
  if (*tail != '\0' && *tail != '%') {
    throw std::runtime_error(
        "DiskMatrix MTX import: unexpected trailing token");
  }
  if (rv < 1 || rv > static_cast<long long>(nrow) || cv < 1 ||
      cv > static_cast<long long>(ncol)) {
    throw std::runtime_error(
        "DiskMatrix MTX import: entry index out of bounds");
  }
  r0 = static_cast<int>(rv - 1);
  c0 = static_cast<int>(cv - 1);
  return true;
}

}

// [[Rcpp::export]]
void disk_import_mtx_impl(std::string mtx_path, std::string out_dir,
                          std::string dtype, int block_cols,
                          CharacterVector rownames, CharacterVector colnames,
                          int n_threads = 0) {
  thismatrix_mtx::LineScanner scan(mtx_path);
  std::string line;
  if (!scan.next_line(line) || line.rfind("%%MatrixMarket", 0) != 0) {
    throw std::runtime_error(
        "DiskMatrix MTX import: missing %%MatrixMarket header");
  }
  std::string low = line;
  for (char& ch : low)
    ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
  if (low.find("coordinate") == std::string::npos) {
    throw std::runtime_error(
        "DiskMatrix MTX import: only coordinate MatrixMarket format is "
        "supported");
  }
  const bool is_pattern = (low.find("pattern") != std::string::npos);
  const bool is_integer = (low.find("integer") != std::string::npos);
  const bool is_symmetric = (low.find("symmetric") != std::string::npos);

  bool got_dim_line = false;
  while (scan.next_line(line)) {
    const char* s = line.c_str();
    while (*s == ' ' || *s == '\t') ++s;
    if (*s != '\0' && *s != '%') {
      got_dim_line = true;
      break;
    }
  }
  long long nr_ll = 0, nc_ll = 0, nnz_ll = 0;
  char extra_tok = '\0';
  if (!got_dim_line ||
      std::sscanf(line.c_str(), "%lld %lld %lld %c", &nr_ll, &nc_ll, &nnz_ll,
                  &extra_tok) != 3 ||
      nr_ll < 0 || nc_ll < 0 || nnz_ll < 0 || nr_ll > INT_MAX ||
      nc_ll > INT_MAX) {
    throw std::runtime_error(
        "DiskMatrix MTX import: invalid matrix dimensions header");
  }
  const int nrow = static_cast<int>(nr_ll);
  const int ncol = static_cast<int>(nc_ll);
  const int64_t declared_nnz = static_cast<int64_t>(nnz_ll);
  const int64_t data_start_off = scan.tell_pos();

  const bool auto_dtype = (dtype == "auto");
  auto value_fits_dtype = [](double v, uint32_t d) {
    if (!std::isfinite(v)) return false;
    if (d == thismatrix_disk::kDtypeUint32) {
      return v >= 0.0 && v <= static_cast<double>(UINT32_MAX) &&
             v == std::trunc(v);
    }
    if (d == thismatrix_disk::kDtypeFloat32) {
      return std::abs(v) <=
             static_cast<double>(std::numeric_limits<float>::max());
    }
    return true;
  };
  auto upgrade_dtype = [is_integer](double v, uint32_t cur) {
    if (cur == thismatrix_disk::kDtypeUint32) {
      if (v >= 0.0 && v <= static_cast<double>(UINT32_MAX) &&
          v == std::trunc(v)) {
        return cur;
      }
      if (is_integer) {
        return thismatrix_disk::kDtypeFloat64;
      }
      return std::abs(v) <=
                     static_cast<double>(std::numeric_limits<float>::max())
                 ? thismatrix_disk::kDtypeFloat32
                 : thismatrix_disk::kDtypeFloat64;
    }
    if (cur == thismatrix_disk::kDtypeFloat32 &&
        std::abs(v) > static_cast<double>(std::numeric_limits<float>::max())) {
      return thismatrix_disk::kDtypeFloat64;
    }
    return cur;
  };

  uint32_t dt = thismatrix_disk::kDtypeUint32;
  if (auto_dtype) {
    if (is_pattern) {
      dt = thismatrix_disk::kDtypeUint32;
    } else {
      dt = thismatrix_disk::kDtypeUint32;
      std::string probe;
      int64_t checked = 0;
      while (checked < 50000 && scan.next_line(probe)) {
        int r0 = 0, c0 = 0;
        double v = 0.0;
        if (!thismatrix_mtx::parse_mtx_entry(probe.c_str(), false, nrow, ncol,
                                             r0, c0, v))
          continue;
        ++checked;
        if (is_integer) {
          if (v < 0.0 || v > static_cast<double>(UINT32_MAX) ||
              v != std::trunc(v)) {
            dt = thismatrix_disk::kDtypeFloat64;
            break;
          }
        } else {
          dt = upgrade_dtype(v, dt);
          if (dt == thismatrix_disk::kDtypeFloat64) break;
        }
      }
      scan.rewind_to(data_start_off);
    }
  } else {
    dt = thismatrix_disk::parse_dtype(dtype);
  }

  const uint32_t bc = block_cols > 0 ? static_cast<uint32_t>(block_cols) : 128U;
  const int chunk_cols = std::max<int>(
      static_cast<int>(bc),
      ((16384 + static_cast<int>(bc) - 1) / static_cast<int>(bc)) *
          static_cast<int>(bc));

  auto flush_coo_stripe =
      [&](thismatrix_disk::DiskMatrixWriter& writer, int c_start, int c_end,
          std::vector<std::vector<std::pair<int, double>>>& cols_buf) {
        const int nc_chunk = c_end - c_start;
        if (nc_chunk <= 0) return;
        for (int lc = 0; lc < nc_chunk; ++lc) {
          auto& vec = cols_buf[static_cast<std::size_t>(lc)];
          if (vec.size() > 1) {
            std::sort(vec.begin(), vec.end(),
                      [](const std::pair<int, double>& a,
                         const std::pair<int, double>& b) {
                        return a.first < b.first;
                      });
            std::size_t w = 0;
            for (std::size_t q = 0; q < vec.size(); ++q) {
              if (w > 0 && vec[w - 1].first == vec[q].first) {
                vec[w - 1].second += vec[q].second;
              } else {
                vec[w++] = vec[q];
              }
            }
            vec.resize(w);
          }
          std::size_t keep = 0;
          for (std::size_t q = 0; q < vec.size(); ++q) {
            if (vec[q].second != 0.0) vec[keep++] = vec[q];
          }
          vec.resize(keep);
        }

        int sub_start = 0;
        while (sub_start < nc_chunk) {
          int sub_end = sub_start;
          std::size_t sub_nz = 0;
          while (sub_end < nc_chunk) {
            const std::size_t col_nz =
                cols_buf[static_cast<std::size_t>(sub_end)].size();
            if (col_nz > static_cast<std::size_t>(INT_MAX)) {
              throw std::runtime_error(
                  "DiskMatrix MTX import: column non-zeros exceed INT_MAX");
            }
            if (sub_end > sub_start &&
                sub_nz > static_cast<std::size_t>(INT_MAX) - col_nz) {
              break;
            }
            sub_nz += col_nz;
            ++sub_end;
          }
          const int sub_nc = sub_end - sub_start;
          std::vector<int> p_vec(static_cast<std::size_t>(sub_nc) + 1, 0);
          std::vector<int> i_vec(sub_nz);
          std::vector<double> x_vec(sub_nz);
          std::size_t pos = 0;
          for (int k = 0; k < sub_nc; ++k) {
            auto& vec = cols_buf[static_cast<std::size_t>(sub_start + k)];
            for (const auto& pr : vec) {
              i_vec[pos] = pr.first;
              x_vec[pos] = pr.second;
              ++pos;
            }
            vec.clear();
            p_vec[static_cast<std::size_t>(k + 1)] = static_cast<int>(pos);
          }
          writer.append_csc(p_vec.data(), i_vec.data(), x_vec.data(), sub_nc,
                            n_threads);
          sub_start = sub_end;
        }
      };

  bool optimistic_ok = !is_symmetric;
  if (optimistic_ok) {
    thismatrix_disk::DiskMatrixWriter writer(
        out_dir, static_cast<uint64_t>(nrow), dt, bc);
    int cur_start = 0;
    int cur_end = std::min(ncol, chunk_cols);
    std::vector<std::vector<std::pair<int, double>>> cols_buf(
        static_cast<std::size_t>(std::max(1, cur_end - cur_start)));
    int last_c = -1;
    int64_t parsed_nnz = 0;
    while (scan.next_line(line)) {
      int r0 = 0, c0 = 0;
      double val = 0.0;
      if (!thismatrix_mtx::parse_mtx_entry(line.c_str(), is_pattern, nrow, ncol,
                                           r0, c0, val))
        continue;
      ++parsed_nnz;
      if (auto_dtype && !value_fits_dtype(val, dt)) {
        dt = upgrade_dtype(val, dt);
        optimistic_ok = false;
        break;
      }
      if (c0 < last_c) {
        optimistic_ok = false;
        break;
      }
      last_c = c0;
      while (c0 >= cur_end) {
        Rcpp::checkUserInterrupt();
        flush_coo_stripe(writer, cur_start, cur_end, cols_buf);
        cur_start = cur_end;
        cur_end = std::min(ncol, cur_start + chunk_cols);
        cols_buf.assign(
            static_cast<std::size_t>(std::max(1, cur_end - cur_start)), {});
      }
      cols_buf[static_cast<std::size_t>(c0 - cur_start)].emplace_back(r0, val);
    }
    if (optimistic_ok) {
      if (parsed_nnz != declared_nnz) {
        throw std::runtime_error(
            "DiskMatrix MTX import: entry count does not match header nnz");
      }
      while (cur_start < ncol) {
        Rcpp::checkUserInterrupt();
        flush_coo_stripe(writer, cur_start, cur_end, cols_buf);
        cur_start = cur_end;
        cur_end = std::min(ncol, cur_start + chunk_cols);
        cols_buf.assign(
            static_cast<std::size_t>(std::max(1, cur_end - cur_start)), {});
      }
      writer.finalize(rownames, colnames);
      return;
    }
  }

  if (auto_dtype && !is_pattern) {
    scan.rewind_to(data_start_off);
    int64_t scan_nnz = 0;
    while (scan.next_line(line)) {
      int r0 = 0, c0 = 0;
      double val = 0.0;
      if (!thismatrix_mtx::parse_mtx_entry(line.c_str(), false, nrow, ncol, r0,
                                           c0, val))
        continue;
      ++scan_nnz;
      dt = upgrade_dtype(val, dt);
    }
    if (scan_nnz != declared_nnz) {
      throw std::runtime_error(
          "DiskMatrix MTX import: entry count does not match header nnz");
    }
  } else if (ncol == 0) {
    scan.rewind_to(data_start_off);
    int64_t scan_nnz = 0;
    while (scan.next_line(line)) {
      int r0 = 0, c0 = 0;
      double val = 0.0;
      if (!thismatrix_mtx::parse_mtx_entry(line.c_str(), is_pattern, nrow, ncol,
                                           r0, c0, val))
        continue;
      ++scan_nnz;
    }
    if (scan_nnz != declared_nnz) {
      throw std::runtime_error(
          "DiskMatrix MTX import: entry count does not match header nnz");
    }
  }

  thismatrix_disk::DiskMatrixWriter writer(out_dir, static_cast<uint64_t>(nrow),
                                           dt, bc);
  const int stripe_cols = std::max(chunk_cols, 32768);
  bool checked_nnz = (auto_dtype && !is_pattern) || (ncol == 0);
  for (int c_start = 0; c_start < ncol; c_start += stripe_cols) {
    Rcpp::checkUserInterrupt();
    const int c_end = std::min(ncol, c_start + stripe_cols);
    std::vector<std::vector<std::pair<int, double>>> cols_buf(
        static_cast<std::size_t>(c_end - c_start));
    scan.rewind_to(data_start_off);
    int64_t parsed_nnz = 0;
    while (scan.next_line(line)) {
      int r0 = 0, c0 = 0;
      double val = 0.0;
      if (!thismatrix_mtx::parse_mtx_entry(line.c_str(), is_pattern, nrow, ncol,
                                           r0, c0, val))
        continue;
      ++parsed_nnz;
      if (c0 >= c_start && c0 < c_end) {
        cols_buf[static_cast<std::size_t>(c0 - c_start)].emplace_back(r0, val);
      }
      if (is_symmetric && r0 != c0 && r0 >= c_start && r0 < c_end) {
        cols_buf[static_cast<std::size_t>(r0 - c_start)].emplace_back(c0, val);
      }
    }
    if (!checked_nnz) {
      if (parsed_nnz != declared_nnz) {
        throw std::runtime_error(
            "DiskMatrix MTX import: entry count does not match header nnz");
      }
      checked_nnz = true;
    }
    flush_coo_stripe(writer, c_start, c_end, cols_buf);
  }
  writer.finalize(rownames, colnames);
}
