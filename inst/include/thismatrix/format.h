#ifndef THISMATRIX_FORMAT_H
#define THISMATRIX_FORMAT_H

#include <cstdint>

namespace thismatrix_disk {

constexpr char kMagicV1[8] = {'T', 'H', 'I', 'S', 'M', '0', '0', '1'};
constexpr char kLegacyMagicV1[8] = {'S', 'C', 'O', 'P', 'M', 'T', 'X', '1'};
constexpr uint32_t kFormatVersion = 1;
constexpr uint32_t kDtypeUint32 = 0;
constexpr uint32_t kDtypeFloat32 = 1;
constexpr uint32_t kDtypeFloat64 = 2;
constexpr uint32_t kCodecDeltaVarint = 1;

constexpr int kTransformNone = 0;
constexpr int kTransformLog1pNorm = 1;
constexpr int kTransformRcNorm = 2;
constexpr int kTransformPositive = 3;
constexpr int kTransformTfidf = 4;

struct FileHeader {
  char magic[8];
  uint32_t version;
  uint32_t dtype;
  uint32_t codec;
  uint32_t block_cols;
  uint64_t nrow;
  uint64_t ncol;
  uint64_t nnz;
  uint64_t n_blocks;
  uint32_t has_stats;
  uint32_t reserved[17];
};
static_assert(sizeof(FileHeader) == 128, "FileHeader must be 128 bytes");

struct BlockMeta {
  uint64_t col_start;
  uint32_t col_count;
  uint32_t nnz_block;
  uint64_t idx_offset;
  uint64_t idx_nbytes;
  uint64_t val_offset;
  uint64_t val_nbytes;
  uint64_t colnnz_offset;
};
static_assert(sizeof(BlockMeta) == 56, "BlockMeta must be 56 bytes");

}

#endif
