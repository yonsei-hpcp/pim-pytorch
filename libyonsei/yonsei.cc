#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <unordered_set>
#include <vector>

#include "MultiChannelMemorySystem.h"
#include "add.hh"
#include "dram_buf.hh"
#include "gemv.hh"
#include "kernel.hh"

// "<name>: <cycles>"; util/sweep-*.sh parse these lines
static void report(const char *name, uint64_t cycles) {
  fprintf(stdout, "%s: %lu\n", name, (unsigned long)cycles);
  fflush(stdout);
}

static std::shared_ptr<DRAMSim::MultiChannelMemorySystem>
makeMemory(const char *name) {
  // PIM_SYSTEM_INI overrides the system ini (as in pim-sim's PIMXferFixture)
  const char *system_ini = std::getenv("PIM_SYSTEM_INI");
  if (!system_ini)
#if 0
    system_ini = "system_hbm_64ch.ini";
#else
    system_ini = "third_party/pim-sim/system_hbm_64ch.ini";
#endif

  return make_shared<DRAMSim::MultiChannelMemorySystem>(
      "third_party/pim-sim/ini/HBM2_samsung_2M_16B_x64.ini", system_ini, ".",
      name, 256 * 64);
}

std::vector<float> mv_yonsei(const std::vector<float> &weight,
                             const std::vector<float> &input,
                             const std::vector<unsigned> &channels) {
  unsigned weight_width = input.size();
  unsigned weight_height = weight.size() / weight_width;

  assert(weight.size() == weight_height * weight_width);

  auto mem = makeMemory("gemv");

  pimsim::Kernel kernel(mem);

  std::unordered_set<unsigned> channels_set = {channels.begin(),
                                               channels.end()};
  assert(channels_set.size() == channels.size());
  for (auto ch : channels) {
    assert(ch < pimsim::Kernel::NumChannels);
  }

  pimsim::GeMV gemv(std::move(channels), weight_height, weight_width);

  auto weight_bst = gemv.convertWeight(weight);
  auto input_bst = gemv.convertInput(input);

  const unsigned pim_weight_row = 1000;
  uint64_t pim_weight_base = pimsim::Kernel::genAddr(0, 0, pim_weight_row, 0);
  uint64_t pim_partial_sum_base = pimsim::Kernel::genAddr(0, 0, 1, 0);

  // GEMV_DRAM_BUF=1: the weight comes from, and the output goes to, plain DRAM
  // buffers at consecutive physical addresses (row-major), so the address mapping
  // scheme decides how they interleave over channels and banks. Otherwise the host
  // holds both and writes the weight straight into the PIM layout.
  const char *dram_buf_env = std::getenv("GEMV_DRAM_BUF");
  bool dram_buf = dram_buf_env && std::strcmp(dram_buf_env, "0") != 0;

  const size_t out_per_bst = sizeof(DRAMSim::BurstType) / sizeof(float);
  pimsim::DRAMBuffer weight_buf{
      pimsim::Kernel::genAddr(0, 0, pimsim::DRAMBuffer::RowBegin, 0),
      weight_bst.size()};
  pimsim::DRAMBuffer output_buf{
      weight_buf.end(), (weight_height + out_per_bst - 1) / out_per_bst};

  if (dram_buf) {
    // the PIM layout (2 rows per tile per channel) must stay below the buffers
    unsigned tiles = gemv.grid_height * gemv.grid_width;
    unsigned tiles_per_ch =
        (tiles + gemv.channels.size() - 1) / gemv.channels.size();
    if (pim_weight_row + 2 * tiles_per_ch > pimsim::DRAMBuffer::RowBegin)
      throw std::runtime_error("PIM weight layout reaches the DRAM buffer rows");

    weight_buf.check("weight_buf");
    output_buf.check("output_buf");

    // initial placement of the weight; not counted
    weight_buf.write(*mem, weight_bst);
    kernel.run();
  }

  uint64_t c0 = mem->currentClockCycle;

  // DRAM -> PIM, staged: the whole read drains before the writes start, since the
  // command queues do not order a burst's write after its read across channels
  std::vector<DRAMSim::BurstType> loaded_bst;
  if (dram_buf) {
    weight_buf.read(*mem, loaded_bst);
    kernel.run();
    report("load_weight", mem->currentClockCycle - c0);
  }

  uint64_t cw = mem->currentClockCycle;

  gemv.copyWeight(*mem, pim_weight_base, dram_buf ? loaded_bst : weight_bst);

  kernel.run();
  uint64_t c1 = mem->currentClockCycle;
  report("copy_weight", c1 - cw);

  gemv.runPIM(*mem, kernel, pim_partial_sum_base, pim_weight_base, input_bst);

  kernel.run();
  uint64_t c2 = mem->currentClockCycle;
  report("run_PIM", c2 - c1);

  auto partial_sum_bst = gemv.getPartialSum(*mem, pim_partial_sum_base);

  kernel.run();

  kernel.run();
  uint64_t c3 = mem->currentClockCycle;
  report("copy_result", c3 - c2);

#if 0
  for (unsigned i = 0; i < partial_sum_bst.size(); i++) {
    fprintf(stdout, "[%u] %s\n", i, partial_sum_bst[i].fp16ToStr().c_str());
    fflush(stdout);
  }
#endif

  // the host reduces the partial sums (not timed)
  auto output = gemv.reducePartialSum(partial_sum_bst);

  if (!dram_buf) {
    report("total", c3 - c0);
    return output;
  }

  // host -> DRAM: the output vector as fp32
  std::vector<DRAMSim::BurstType> output_bst(output_buf.num_bursts);
  for (size_t i = 0; i < output.size(); i++)
    output_bst[i / out_per_bst].fp32Data_[i % out_per_bst] = output[i];
  output_buf.write(*mem, output_bst);
  kernel.run();
  uint64_t c4 = mem->currentClockCycle;
  report("store_result", c4 - c3);

  report("total", c4 - c0);

  // hand back what the output buffer holds (read back, not timed)
  std::vector<DRAMSim::BurstType> stored_bst;
  output_buf.read(*mem, stored_bst);
  kernel.run();
  for (size_t i = 0; i < output.size(); i++)
    output[i] = stored_bst[i / out_per_bst].fp32Data_[i % out_per_bst];

  return output;
}

std::vector<float> add_yonsei(const std::vector<float> &a,
                              const std::vector<float> &b,
                              const std::vector<unsigned> &channels) {
  if (a.size() != b.size())
    throw std::invalid_argument("add_yonsei: operand sizes differ");

  auto mem = makeMemory("add");
  pimsim::Kernel kernel(mem);
  pimsim::Add add(channels, a.size());

  auto a_bst = add.convertInput(a);
  auto b_bst = add.convertInput(b);

  uint64_t c0 = mem->currentClockCycle;

  add.copyInput(*mem, pimsim::Add::Input0, a_bst);
  add.copyInput(*mem, pimsim::Add::Input1, b_bst);
  kernel.run();
  uint64_t c1 = mem->currentClockCycle;
  report("copy_input", c1 - c0);

  add.runPIM(*mem, kernel);
  kernel.run();
  uint64_t c2 = mem->currentClockCycle;
  report("run_PIM", c2 - c1);

  auto output_bst = add.getOutput(*mem);
  kernel.run();
  uint64_t c3 = mem->currentClockCycle;
  report("copy_result", c3 - c2);
  report("total", c3 - c0);

  return add.convertOutput(output_bst);
}
