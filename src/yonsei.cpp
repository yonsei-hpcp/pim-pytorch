#include "yonsei.h"

#include <ATen/native/pim-sim/Burst.h>
#include <ATen/native/pim-sim/PIMCmdGen.h>
#include <ATen/native/pim-sim/PIMKernel.h>
#include <ATen/native/pim-sim/KernelAddrGen.h>
#include <ATen/native/pim-sim/MultiChannelMemorySystem.h>

#include <ATen/ops/empty.h>

#include <cstdio>
#include <filesystem>

namespace at {
namespace native {

Tensor Yonsei::yonsei(Tensor &result, const Tensor &self, const Tensor &vec){
  run_hbm_pim(result, self, vec);
  return result;
}

void Yonsei::run_hbm_pim(Tensor &result, const Tensor &self, const Tensor &vec) {
// similar to `TEST_F(PIMKernelFixture, gemv)` function in `KernelTestCases.h`
  std::shared_ptr<MultiChannelMemorySystem> mem = make_shared<MultiChannelMemorySystem>(
    "./third_party/pim-sim/ini/HBM2_samsung_2M_16B_x64.ini", // deviceIniFilename
    "./third_party/pim-sim/system_hbm_1ch.ini", // systemIniFilename
    ".", // pwd
    "example_app", // traceFilename
    256 * 64 * 2 // megsOfMemory
  );

  std::shared_ptr<PIMKernel> kernel = make_shared<PIMKernel>(mem, NUM_PIM_CHAN, NUM_PIM_RANK);

  uint32_t batch_size = 1;
  // uint32_t output_dim = 4096;
  // uint32_t input_dim = 128;
  uint32_t output_dim = self.size(0);
  uint32_t input_dim  = self.size(1);

  BurstType *data_m_burst = new BurstType[output_dim * (input_dim / HBM_PIM_SIMD_WIDTH)];
  // <<<<<<< similar to `PIMKernel::preloadGemv` function
  int input_tile_size = kernel->num_grfA_;
  int output_tile_size = kernel->num_grfB_ * kernel->num_total_pim_blocks_;

  int ch_idx = 0, ra_idx = 0, bg_idx = 0, bank_idx = 0;
  unsigned row = 0, col = 0;
  uint64_t addr;

  unsigned even_starting_row = 0, odd_starting_row = 0;
  unsigned even_starting_col = 0, odd_starting_col = 0;

  for (int y = 0; y < output_dim; y += output_tile_size) {
    for (int x = 0; x < (input_dim / HBM_PIM_SIMD_WIDTH); x += input_tile_size) {
      bool is_odd = ((x / input_tile_size) % 2 == 1) ? true : false;

      for (int tiled_y = 0; tiled_y < output_tile_size; tiled_y += kernel->num_grfB_) {
        row = (is_odd) ? odd_starting_row : even_starting_row;
        col = (is_odd) ? odd_starting_col : even_starting_col;

        for (int grfb_idx = 0; grfb_idx < kernel->num_grfB_; grfb_idx++) {
          for (int grfa_idx = 0; grfa_idx < kernel->num_grfA_; grfa_idx++, col++) {
            addr = kernel->pim_addr_mgr_->addrGenSafe(ch_idx, ra_idx, bg_idx, bank_idx + is_odd,
                                              row, col);
            int d_idx = (y + tiled_y + grfb_idx) * (input_dim / HBM_PIM_SIMD_WIDTH) + x + grfa_idx;
            // printf("yonsei y %d x %d tiled_y %d grfb_idx %d grfa_idx %d d_idx %d addr 0x%lx\n", y, x, tiled_y, grfb_idx, grfa_idx, d_idx, addr);
            data_m_burst[d_idx].set(
              convertF2H(*(self.const_data_ptr<float>() + HBM_PIM_SIMD_WIDTH * d_idx +  0)), convertF2H(*(self.const_data_ptr<float>() + HBM_PIM_SIMD_WIDTH * d_idx +  1)),
              convertF2H(*(self.const_data_ptr<float>() + HBM_PIM_SIMD_WIDTH * d_idx +  2)), convertF2H(*(self.const_data_ptr<float>() + HBM_PIM_SIMD_WIDTH * d_idx +  3)),
              convertF2H(*(self.const_data_ptr<float>() + HBM_PIM_SIMD_WIDTH * d_idx +  4)), convertF2H(*(self.const_data_ptr<float>() + HBM_PIM_SIMD_WIDTH * d_idx +  5)),
              convertF2H(*(self.const_data_ptr<float>() + HBM_PIM_SIMD_WIDTH * d_idx +  6)), convertF2H(*(self.const_data_ptr<float>() + HBM_PIM_SIMD_WIDTH * d_idx +  7)),
              convertF2H(*(self.const_data_ptr<float>() + HBM_PIM_SIMD_WIDTH * d_idx +  8)), convertF2H(*(self.const_data_ptr<float>() + HBM_PIM_SIMD_WIDTH * d_idx +  9)),
              convertF2H(*(self.const_data_ptr<float>() + HBM_PIM_SIMD_WIDTH * d_idx + 10)), convertF2H(*(self.const_data_ptr<float>() + HBM_PIM_SIMD_WIDTH * d_idx + 11)),
              convertF2H(*(self.const_data_ptr<float>() + HBM_PIM_SIMD_WIDTH * d_idx + 12)), convertF2H(*(self.const_data_ptr<float>() + HBM_PIM_SIMD_WIDTH * d_idx + 13)),
              convertF2H(*(self.const_data_ptr<float>() + HBM_PIM_SIMD_WIDTH * d_idx + 14)), convertF2H(*(self.const_data_ptr<float>() + HBM_PIM_SIMD_WIDTH * d_idx + 15))
            );
            // printf("yonsei burst %s\n", burst.fp16ToStr().c_str());
            kernel->mem_->addTransaction(true, addr, &data_m_burst[d_idx]);
          }
        }
        is_odd ? kernel->changeBank(pimBankType::ODD_BANK, ch_idx, ra_idx, bg_idx, bank_idx,
                            odd_starting_row, odd_starting_col, row, col)
               : kernel->changeBank(pimBankType::EVEN_BANK, ch_idx, ra_idx, bg_idx, bank_idx,
                              even_starting_row, even_starting_col, row, col);
      }
    }
  }
  // >>>>>>> similar to `PIMKernel::preloadGemv` function

  // <<<<<<< similar to `PIMKernel::executeGemv` function
  BurstType *data_v_burst = new BurstType[input_dim / HBM_PIM_SIMD_WIDTH];
  int num_output_tiles = ceil(((double)output_dim / (kernel->num_total_pim_blocks_)) / kernel->num_grfB_);
  int num_input_tiles = ceil((double)(input_dim / HBM_PIM_SIMD_WIDTH) / (double)kernel->num_grfA_);
  int num_batch = batch_size;

  vector<PIMCmd> pim_cmds;
  int num_jump_of_even_bank = kernel->num_grfB_ * ceil((double)num_input_tiles / 2) - 1;
  int num_jump_of_odd_bank = kernel->num_grfB_ * floor(num_input_tiles / 2) - 1;
  pim_cmds =
      PIMCmdGen::getPIMCmds(KernelType::GEMV, 0, num_jump_of_odd_bank, num_jump_of_even_bank);
  // for (int i = 0; i < pim_cmds.size(); ++i)
  //   printf("yonsei %x %s\n", pim_cmds[i].toInt(), pim_cmds[i].toStr().c_str());

  kernel->setControl(&(kernel->bst_hab_pim_), true, kernel->getToggleCond(), false, true);
  kernel->parkIn();
  kernel->changePIMMode(dramMode::SB, dramMode::HAB);
  kernel->programCrf(pim_cmds);

  for (int j = 0; j < num_output_tiles; j++) {
    for (int b = 0; b < num_batch; b++) {
      kernel->changePIMMode(dramMode::HAB, dramMode::HAB_PIM);  // PC reset.

      int col = num_output_tiles * num_input_tiles / 2 * kernel->num_grfA_ * kernel->num_grfB_ +
                (j + b) * kernel->num_grfB_;
      for (int i = 0; i < num_input_tiles; i += 2) {
        for (int ch_idx = 0; ch_idx < kernel->num_pim_chans_; ch_idx++) {
          for (int ra_idx = 0; ra_idx < kernel->num_pim_ranks_; ra_idx++) {
            // input upload to GRF
            for (int gidx = 0; gidx < kernel->num_grfA_; gidx++) {
              string str = "WRIO_TO_GRF_";
              uint64_t addr =
                  kernel->pim_addr_mgr_->addrGen(ch_idx, ra_idx, 0, 1, kernel->pim_reg_ra_, 0x8 + gidx);
              int input_idx =
                  b * kernel->num_grfA_ * num_input_tiles + i * kernel->num_grfA_ + gidx;
              // printf("yonsei j %d b %d i %d ch_idx %d ra_idx %d gidx %d input_idx %d addr 0x%lx\n", j, b, i, ch_idx, ra_idx, gidx, input_idx, addr);
              data_v_burst[input_idx].set(
                convertF2H(*(vec.const_data_ptr<float>() + HBM_PIM_SIMD_WIDTH * input_idx +  0)), convertF2H(*(vec.const_data_ptr<float>() + HBM_PIM_SIMD_WIDTH * input_idx +  1)),
                convertF2H(*(vec.const_data_ptr<float>() + HBM_PIM_SIMD_WIDTH * input_idx +  2)), convertF2H(*(vec.const_data_ptr<float>() + HBM_PIM_SIMD_WIDTH * input_idx +  3)),
                convertF2H(*(vec.const_data_ptr<float>() + HBM_PIM_SIMD_WIDTH * input_idx +  4)), convertF2H(*(vec.const_data_ptr<float>() + HBM_PIM_SIMD_WIDTH * input_idx +  5)),
                convertF2H(*(vec.const_data_ptr<float>() + HBM_PIM_SIMD_WIDTH * input_idx +  6)), convertF2H(*(vec.const_data_ptr<float>() + HBM_PIM_SIMD_WIDTH * input_idx +  7)),
                convertF2H(*(vec.const_data_ptr<float>() + HBM_PIM_SIMD_WIDTH * input_idx +  8)), convertF2H(*(vec.const_data_ptr<float>() + HBM_PIM_SIMD_WIDTH * input_idx +  9)),
                convertF2H(*(vec.const_data_ptr<float>() + HBM_PIM_SIMD_WIDTH * input_idx + 10)), convertF2H(*(vec.const_data_ptr<float>() + HBM_PIM_SIMD_WIDTH * input_idx + 11)),
                convertF2H(*(vec.const_data_ptr<float>() + HBM_PIM_SIMD_WIDTH * input_idx + 12)), convertF2H(*(vec.const_data_ptr<float>() + HBM_PIM_SIMD_WIDTH * input_idx + 13)),
                convertF2H(*(vec.const_data_ptr<float>() + HBM_PIM_SIMD_WIDTH * input_idx + 14)), convertF2H(*(vec.const_data_ptr<float>() + HBM_PIM_SIMD_WIDTH * input_idx + 15))
              );
              // printf("yonsei burst %s\n", data_v_burst[input_idx].fp16ToStr().c_str());
              kernel->mem_->addTransaction(true, addr, str, &data_v_burst[input_idx]);
            }
            kernel->mem_->addBarrier(ch_idx);
          }
        }

        unsigned roww = 0;
        unsigned coll = (kernel->num_grfA_ * kernel->num_grfB_) * (i / 2 + j * num_input_tiles / 2);

        for (int c_idx = 0; c_idx < 64; c_idx += 8)
            kernel->addTransactionAll(false, 0, (int)pimBankType::EVEN_BANK, roww, coll + c_idx, "MAC_", &(kernel->null_bst_), true, kernel->num_grfA_);
      }
      for (int i = 1; i < num_input_tiles; i += 2) {
        for (int ch_idx = 0; ch_idx < kernel->num_pim_chans_; ch_idx++) {
          for (int ra_idx = 0; ra_idx < kernel->num_pim_ranks_; ra_idx++) {
            // input upload to GRF
            for (int gidx = 0; gidx < kernel->num_grfA_; gidx++) {
              string str = "WRIO_TO_GRF_";
              uint64_t addr =
                  kernel->pim_addr_mgr_->addrGen(ch_idx, ra_idx, 0, 1, kernel->pim_reg_ra_, 0x8 + gidx);
              int input_idx =
                  b * kernel->num_grfA_ * num_input_tiles + i * kernel->num_grfA_ + gidx;
              // printf("yonsei j %d b %d i %d ch_idx %d ra_idx %d gidx %d input_idx %d addr 0x%lx\n", j, b, i, ch_idx, ra_idx, gidx, input_idx, addr);
              data_v_burst[input_idx].set(
                convertF2H(*(vec.const_data_ptr<float>() + HBM_PIM_SIMD_WIDTH * input_idx +  0)), convertF2H(*(vec.const_data_ptr<float>() + HBM_PIM_SIMD_WIDTH * input_idx +  1)),
                convertF2H(*(vec.const_data_ptr<float>() + HBM_PIM_SIMD_WIDTH * input_idx +  2)), convertF2H(*(vec.const_data_ptr<float>() + HBM_PIM_SIMD_WIDTH * input_idx +  3)),
                convertF2H(*(vec.const_data_ptr<float>() + HBM_PIM_SIMD_WIDTH * input_idx +  4)), convertF2H(*(vec.const_data_ptr<float>() + HBM_PIM_SIMD_WIDTH * input_idx +  5)),
                convertF2H(*(vec.const_data_ptr<float>() + HBM_PIM_SIMD_WIDTH * input_idx +  6)), convertF2H(*(vec.const_data_ptr<float>() + HBM_PIM_SIMD_WIDTH * input_idx +  7)),
                convertF2H(*(vec.const_data_ptr<float>() + HBM_PIM_SIMD_WIDTH * input_idx +  8)), convertF2H(*(vec.const_data_ptr<float>() + HBM_PIM_SIMD_WIDTH * input_idx +  9)),
                convertF2H(*(vec.const_data_ptr<float>() + HBM_PIM_SIMD_WIDTH * input_idx + 10)), convertF2H(*(vec.const_data_ptr<float>() + HBM_PIM_SIMD_WIDTH * input_idx + 11)),
                convertF2H(*(vec.const_data_ptr<float>() + HBM_PIM_SIMD_WIDTH * input_idx + 12)), convertF2H(*(vec.const_data_ptr<float>() + HBM_PIM_SIMD_WIDTH * input_idx + 13)),
                convertF2H(*(vec.const_data_ptr<float>() + HBM_PIM_SIMD_WIDTH * input_idx + 14)), convertF2H(*(vec.const_data_ptr<float>() + HBM_PIM_SIMD_WIDTH * input_idx + 15))
              );
              // printf("yonsei burst %s\n", data_v_burst[input_idx].fp16ToStr().c_str());
              kernel->mem_->addTransaction(true, addr, str, &data_v_burst[input_idx]);
            }
            kernel->mem_->addBarrier(ch_idx);
          }
        }

        unsigned roww = 0;
        unsigned coll = (kernel->num_grfA_ * kernel->num_grfB_) * (i / 2 + j * num_input_tiles / 2);

        for (int c_idx = 0; c_idx < 64; c_idx += 8)
          kernel->addTransactionAll(false, 0, (int)pimBankType::ODD_BANK, roww, coll + c_idx, "MAC_", &(kernel->null_bst_), true, kernel->num_grfA_);
      }
      kernel->addTransactionAll(true, 0, 1, 0, col, "GRFB_TO_BANK_", &(kernel->null_bst_), true, kernel->num_grf_);
      kernel->changePIMMode(dramMode::HAB_PIM, dramMode::HAB);  // for grfBReset
    }
  }
  kernel->changePIMMode(dramMode::HAB, dramMode::SB);
  kernel->parkOut();
  // >>>>>>> similar to `PIMKernel::executeGemv` function

  unsigned end_col = kernel->getResultColGemv(std::ceil(input_dim / ((getConfigParam(UINT, "JEDEC_DATA_BUS_BITS") * getConfigParam(UINT, "BL") / 8) / 2)), output_dim);

  // <<<<<<< similar to `PIMKernel::readResult` function
  BurstType *data_mv_burst = new BurstType[(output_dim * batch_size)];
  unsigned starting_row = 0;
  unsigned starting_col = end_col;

  ch_idx = 0;
  ra_idx = 0;
  bg_idx = 0;
  bank_idx = 0;
  int bank_offset = (int)pimBankType::ODD_BANK % 2;

  for (int x = 0; x < (output_dim * batch_size); x += kernel->num_grf_) {
    unsigned row = starting_row;
    unsigned col = starting_col;

    for (int grf_idx = 0; grf_idx < kernel->num_grf_; grf_idx++) {
      addr = kernel->pim_addr_mgr_->addrGenSafe(ch_idx, ra_idx, bg_idx, bank_idx + bank_offset, row,
                                        col);
      data_mv_burst[x + grf_idx].set(
        convertF2H(0.0f), convertF2H(0.0f),
        convertF2H(0.0f), convertF2H(0.0f),
        convertF2H(0.0f), convertF2H(0.0f),
        convertF2H(0.0f), convertF2H(0.0f),
        convertF2H(0.0f), convertF2H(0.0f),
        convertF2H(0.0f), convertF2H(0.0f),
        convertF2H(0.0f), convertF2H(0.0f),
        convertF2H(0.0f), convertF2H(0.0f)
      );
      kernel->mem_->addTransaction(false, 0 + addr, "output", &data_mv_burst[x + grf_idx]);
      // printf("yonsei x %d grf_idx %d addr 0x%lx\n", x, grf_idx, addr);
      col++;
    }
    kernel->changeBank(pimBankType::ODD_BANK, ch_idx, ra_idx, bg_idx, bank_idx, starting_row, starting_col, row, col);
  }
  // >>>>>>> similar to `PIMKernel::readResult` function

  kernel->runPIM();

  for (int x = 0; x < (output_dim * batch_size); ++x) {
    // printf("yonsei x %d sum %f batch %s\n", x, convertH2F(data_mv_burst[x].fp16ReduceSum()), data_mv_burst[x].fp16ToStr().c_str());
    *(result.mutable_data_ptr<float>() + x) = convertH2F(data_mv_burst[x].fp16ReduceSum());
    // printf("yonsei x %d rst %f %f\n", x, convertH2F(data_mv_burst[x].fp16ReduceSum()), *(mv.const_data_ptr<float>() + x));
  }

  delete[] data_m_burst;
  delete[] data_v_burst;
  delete[] data_mv_burst;

  return;
}

}
}
