enable_language(C)
set(_ncx_zd "${_engine_root}/third_party/zstd-dec")
add_library(ncx_zstd STATIC
  ${_ncx_zd}/common/debug.c ${_ncx_zd}/common/entropy_common.c ${_ncx_zd}/common/error_private.c
  ${_ncx_zd}/common/fse_decompress.c ${_ncx_zd}/common/xxhash.c ${_ncx_zd}/common/zstd_common.c
  ${_ncx_zd}/decompress/huf_decompress.c ${_ncx_zd}/decompress/zstd_ddict.c
  ${_ncx_zd}/decompress/zstd_decompress.c ${_ncx_zd}/decompress/zstd_decompress_block.c)
target_include_directories(ncx_zstd PUBLIC ${_ncx_zd} ${_ncx_zd}/common ${_ncx_zd}/decompress)
target_compile_definitions(ncx_zstd PRIVATE ZSTD_DISABLE_ASM=1)
