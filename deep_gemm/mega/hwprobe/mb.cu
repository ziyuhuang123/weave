// Weave hardware-primitive microbenchmarks (single process, P2P over NVLink).
// Measures the physical constants the Weave knob formulas need:
//   hbm_read      local HBM read bandwidth vs #SMs (B_hbm, per-SM rate)
//   copy          local HBM->HBM copy bandwidth (dedup fan-out primitive)
//   p2p_read      one GPU pulls from one peer: sweep (SMs, warps/SM, bytes-in-flight/warp)
//   p2p_write     one GPU stores to one peer: same sweep
//   a2a_read      every GPU pulls from all peers at once (dispatch pattern): per-GPU ingress
//   a2a_write     every GPU stores to all peers at once (scatter pattern): per-GPU egress
//   lat           dependent-load latency: local HBM, peer (cold, first touch)
//   flag          cross-GPU flag ping-pong (st.release.sys / ld.acquire.sys), one-way latency
// Output: one JSON object per line on stdout.
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <vector>
#include <algorithm>
#include <string>
#include <cstring>

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
  fprintf(stderr, "CUDA %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); exit(1);} } while (0)

__device__ __forceinline__ uint4 ld16(const uint4* p) {
  uint4 r;
  asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p) : "memory");
  return r;
}
__device__ __forceinline__ void st16(uint4* p, uint4 v) {
  asm volatile("st.global.v4.u32 [%0], {%1,%2,%3,%4};" :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}

// Each warp: `iters` rounds; per round it issues U independent 16B loads per lane
// (bytes in flight per warp = U*32*16 = 512*U) and then consumes them.
// Peer selection: warp gw reads src[gw % nsrc] (nsrc=1 for single-peer tests).
struct Srcs { const uint4* p[8]; int n; };

template <int U>
__global__ void read_kernel(Srcs s, size_t nvec, int iters, size_t offset_vec, unsigned* sink) {
  const int lane = threadIdx.x & 31;
  const size_t gw = (size_t)blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  const size_t tw = (size_t)gridDim.x * (blockDim.x >> 5);
  const uint4* src = s.p[gw % s.n];
  unsigned acc = 0;
  for (int it = 0; it < iters; ++it) {
    size_t base = ((size_t)it * tw + gw) * (U * 32) + offset_vec;
    uint4 r[U];
#pragma unroll
    for (int u = 0; u < U; ++u) r[u] = ld16(src + ((base + u * 32 + lane) & (nvec - 1)));
#pragma unroll
    for (int u = 0; u < U; ++u) acc ^= r[u].x ^ r[u].y ^ r[u].z ^ r[u].w;
  }
  if (acc == 0x9e3779b9u) sink[0] = acc;  // practically never; defeats DCE
}

struct Dsts { uint4* p[8]; int n; };

template <int U>
__global__ void write_kernel(Dsts d, size_t nvec, int iters, size_t offset_vec) {
  const int lane = threadIdx.x & 31;
  const size_t gw = (size_t)blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  const size_t tw = (size_t)gridDim.x * (blockDim.x >> 5);
  uint4* dst = d.p[gw % d.n];
  uint4 v = make_uint4((unsigned)gw, (unsigned)lane, 1u, 2u);
  for (int it = 0; it < iters; ++it) {
    size_t base = ((size_t)it * tw + gw) * (U * 32) + offset_vec;
#pragma unroll
    for (int u = 0; u < U; ++u) st16(dst + ((base + u * 32 + lane) & (nvec - 1)), v);
  }
}

// local copy: each warp copies 512*U bytes per round from src to `fan` destinations
template <int U>
__global__ void copy_kernel(const uint4* src, uint4* dst, size_t nvec, int iters, int fan) {
  const int lane = threadIdx.x & 31;
  const size_t gw = (size_t)blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  const size_t tw = (size_t)gridDim.x * (blockDim.x >> 5);
  for (int it = 0; it < iters; ++it) {
    size_t base = ((size_t)it * tw + gw) * (U * 32);
    uint4 r[U];
#pragma unroll
    for (int u = 0; u < U; ++u) r[u] = ld16(src + ((base + u * 32 + lane) & (nvec - 1)));
    for (int f = 0; f < fan; ++f) {
      size_t o = (base + (size_t)f * (nvec / 4)) ;
#pragma unroll
      for (int u = 0; u < U; ++u) st16(dst + ((o + u * 32 + lane) & (nvec - 1)), r[u]);
    }
  }
}

// dependent-load chain; returns ns per hop via globaltimer
__global__ void chase_kernel(const unsigned long long* chain, unsigned long long start, int hops, unsigned long long* out) {
  unsigned long long idx = start, t0, t1;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
  for (int i = 0; i < hops; ++i) {
    unsigned long long nxt;
    asm volatile("ld.global.cv.u64 %0, [%1];" : "=l"(nxt) : "l"(chain + idx) : "memory");
    idx = nxt;
  }
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t1));
  out[0] = t1 - t0;
  out[1] = idx;
}

__device__ __forceinline__ void st_rel_sys(int* p, int v) {
  asm volatile("st.release.sys.global.s32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ int ld_acq_sys(const int* p) {
  int v; asm volatile("ld.acquire.sys.global.s32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v;
}
__global__ void pingpong(int* my_flag, int* peer_flag, int iters, int initiator, unsigned long long* out) {
  unsigned long long t0, t1;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
  for (int i = 1; i <= iters; ++i) {
    if (initiator) { st_rel_sys(peer_flag, i); while (ld_acq_sys(my_flag) != i) {} }
    else { while (ld_acq_sys(my_flag) != i) {} st_rel_sys(peer_flag, i); }
  }
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t1));
  out[0] = t1 - t0;
}

static int g_ndev = 0, g_nsm = 0;
static std::vector<uint4*> g_buf;      // big buffer per device
static size_t g_buf_bytes = 0;
static unsigned* g_sink[8];

template <int U>
static void launch_read(int dev, Srcs s, size_t nvec, int nsm, int wps, int iters, size_t off, cudaStream_t st) {
  CK(cudaSetDevice(dev));
  read_kernel<U><<<nsm, 32 * wps, 0, st>>>(s, nvec, iters, off, g_sink[dev]);
}
template <int U>
static void launch_write(int dev, Dsts d, size_t nvec, int nsm, int wps, int iters, size_t off, cudaStream_t st) {
  CK(cudaSetDevice(dev));
  write_kernel<U><<<nsm, 32 * wps, 0, st>>>(d, nvec, iters, off);
}
static void dispatch_read(int U, int dev, Srcs s, size_t nvec, int nsm, int wps, int iters, size_t off, cudaStream_t st) {
  switch (U) { case 1: launch_read<1>(dev, s, nvec, nsm, wps, iters, off, st); break;
    case 2: launch_read<2>(dev, s, nvec, nsm, wps, iters, off, st); break;
    case 4: launch_read<4>(dev, s, nvec, nsm, wps, iters, off, st); break;
    case 8: launch_read<8>(dev, s, nvec, nsm, wps, iters, off, st); break;
    default: launch_read<16>(dev, s, nvec, nsm, wps, iters, off, st); }
}
static void dispatch_write(int U, int dev, Dsts d, size_t nvec, int nsm, int wps, int iters, size_t off, cudaStream_t st) {
  switch (U) { case 1: launch_write<1>(dev, d, nvec, nsm, wps, iters, off, st); break;
    case 2: launch_write<2>(dev, d, nvec, nsm, wps, iters, off, st); break;
    case 4: launch_write<4>(dev, d, nvec, nsm, wps, iters, off, st); break;
    case 8: launch_write<8>(dev, d, nvec, nsm, wps, iters, off, st); break;
    default: launch_write<16>(dev, d, nvec, nsm, wps, iters, off, st); }
}

// Run `nlaunch` concurrent kernels (one per entry in devs); returns per-device ms (median of reps).
struct Job { int dev; bool write; Srcs s; Dsts d; };
static std::vector<double> run_jobs(const std::vector<Job>& jobs, size_t nvec, int U, int nsm, int wps,
                                    double target_ms, int reps, int* iters_out) {
  int n = (int)jobs.size();
  std::vector<cudaStream_t> st(n);
  std::vector<cudaEvent_t> e0(n), e1(n);
  for (int i = 0; i < n; ++i) { CK(cudaSetDevice(jobs[i].dev)); CK(cudaStreamCreate(&st[i]));
    CK(cudaEventCreate(&e0[i])); CK(cudaEventCreate(&e1[i])); }
  auto once = [&](int iters, size_t off, std::vector<double>& ms) {
    for (int i = 0; i < n; ++i) { CK(cudaSetDevice(jobs[i].dev)); CK(cudaEventRecord(e0[i], st[i]));
      if (jobs[i].write) dispatch_write(U, jobs[i].dev, jobs[i].d, nvec, nsm, wps, iters, off, st[i]);
      else dispatch_read(U, jobs[i].dev, jobs[i].s, nvec, nsm, wps, iters, off, st[i]);
      CK(cudaEventRecord(e1[i], st[i])); }
    for (int i = 0; i < n; ++i) { CK(cudaSetDevice(jobs[i].dev)); CK(cudaEventSynchronize(e1[i]));
      float t; CK(cudaEventElapsedTime(&t, e0[i], e1[i])); ms[i] = t; }
  };
  std::vector<double> ms(n);
  int iters = 4;
  once(iters, 0, ms);  // warm + calibrate
  double mx = *std::max_element(ms.begin(), ms.end());
  iters = std::max(4, std::min(200000, (int)(iters * target_ms / std::max(mx, 1e-3))));
  std::vector<std::vector<double>> all(n);
  for (int r = 0; r < reps; ++r) { once(iters, (size_t)r * 7919 * 4096 % nvec, ms); for (int i = 0; i < n; ++i) all[i].push_back(ms[i]); }
  std::vector<double> med(n);
  for (int i = 0; i < n; ++i) { std::sort(all[i].begin(), all[i].end()); med[i] = all[i][all[i].size() / 2]; }
  for (int i = 0; i < n; ++i) { CK(cudaSetDevice(jobs[i].dev)); CK(cudaStreamDestroy(st[i])); CK(cudaEventDestroy(e0[i])); CK(cudaEventDestroy(e1[i])); }
  *iters_out = iters;
  return med;
}

static void emit_bw(const char* test, int src, int dst, int nsm, int wps, int U, size_t foot, int iters, double ms, int npeers) {
  double bytes = (double)nsm * wps * iters * U * 512.0;
  printf("{\"test\":\"%s\",\"dev\":%d,\"peer\":%d,\"nsm\":%d,\"wps\":%d,\"U\":%d,\"inflight_B_per_warp\":%d,"
         "\"footprint_MB\":%.1f,\"npeers\":%d,\"bytes\":%.0f,\"ms\":%.4f,\"GBps\":%.2f}\n",
         test, src, dst, nsm, wps, U, U * 512, foot / 1048576.0, npeers, bytes, ms, bytes / (ms * 1e6));
  fflush(stdout);
}

int main(int argc, char** argv) {
  std::string only = argc > 1 ? argv[1] : "all";
  CK(cudaGetDeviceCount(&g_ndev));
  if (g_ndev > 8) g_ndev = 8;
  cudaDeviceProp p; CK(cudaGetDeviceProperties(&p, 0));
  g_nsm = p.multiProcessorCount;
  printf("{\"test\":\"info\",\"name\":\"%s\",\"cc\":\"%d.%d\",\"nsm\":%d,\"ndev\":%d,\"l2_MB\":%.1f,\"smem_per_sm\":%zu}\n",
         p.name, p.major, p.minor, g_nsm, g_ndev, p.l2CacheSize / 1048576.0, p.sharedMemPerMultiprocessor);
  g_buf_bytes = (size_t)2 << 30;  // 2 GiB per device
  g_buf.resize(g_ndev);
  for (int d = 0; d < g_ndev; ++d) {
    CK(cudaSetDevice(d));
    CK(cudaMalloc(&g_buf[d], g_buf_bytes)); CK(cudaMemset(g_buf[d], 1, g_buf_bytes));
    CK(cudaMalloc(&g_sink[d], 64));
    for (int e = 0; e < g_ndev; ++e) if (e != d) {
      int ok = 0; CK(cudaDeviceCanAccessPeer(&ok, d, e));
      if (ok) { cudaError_t r = cudaDeviceEnablePeerAccess(e, 0); if (r != cudaSuccess && r != cudaErrorPeerAccessAlreadyEnabled) CK(r); cudaGetLastError(); }
    }
  }
  for (int d = 0; d < g_ndev; ++d) { CK(cudaSetDevice(d)); CK(cudaDeviceSynchronize()); }

  const size_t vec_big = g_buf_bytes / 16;          // 2 GiB footprint (HBM-resident)
  const size_t vec_l2 = ((size_t)32 << 20) / 16;    // 32 MiB footprint (fits in L2)
  std::vector<int> sms_sweep = {1, 2, 4, 8, 16, 32, 64, 96, 128};
  sms_sweep.push_back(g_nsm);
  const int reps = 5;

  // 1. local HBM read vs SMs
  if (only == "all" || only == "hbm") {
    for (int nsm : sms_sweep) for (int wps : {8, 16}) {
      int U = 8, iters; Srcs s{}; s.p[0] = g_buf[0]; s.n = 1;
      auto ms = run_jobs({Job{0, false, s, Dsts{}}}, vec_big, U, nsm, wps, 2.0, reps, &iters);
      emit_bw("hbm_read", 0, 0, nsm, wps, U, g_buf_bytes, iters, ms[0], 0);
    }
  }
  // 2. local copy (fan-out 1..3): bytes counted = read + fan*write
  if (only == "all" || only == "copy") {
    CK(cudaSetDevice(0));
    uint4* dst; CK(cudaMalloc(&dst, g_buf_bytes));
    for (int fan : {1, 2, 3}) {
      cudaEvent_t a, b; CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
      int iters = 64; std::vector<float> v;
      for (int r = 0; r < reps + 1; ++r) {
        CK(cudaEventRecord(a)); copy_kernel<4><<<g_nsm, 32 * 16>>>(g_buf[0], dst, vec_big, iters, fan); CK(cudaEventRecord(b));
        CK(cudaEventSynchronize(b)); float t; CK(cudaEventElapsedTime(&t, a, b)); if (r) v.push_back(t); }
      std::sort(v.begin(), v.end()); double ms = v[v.size() / 2];
      double rd = (double)g_nsm * 16 * iters * 4 * 512.0;
      printf("{\"test\":\"copy\",\"fan\":%d,\"read_bytes\":%.0f,\"write_bytes\":%.0f,\"ms\":%.4f,\"GBps_rd_plus_wr\":%.2f,\"GBps_src_rows\":%.2f}\n",
             fan, rd, rd * fan, ms, rd * (1 + fan) / (ms * 1e6), rd / (ms * 1e6));
      fflush(stdout);
    }
    CK(cudaFree(dst));
  }
  if (g_ndev >= 2) {
    // 3/4. single-peer read & write sweep: dev0 <- dev1
    for (int wr = 0; wr < 2; ++wr) {
      const char* nm = wr ? "p2p_write" : "p2p_read";
      if (!(only == "all" || only == nm)) continue;
      for (int nsm : sms_sweep) for (int wps : {1, 2, 4, 8}) for (int U : {1, 2, 4, 8, 16}) {
        if (nsm < 16 && U == 16) continue;
        for (int fp = 0; fp < (nsm == g_nsm && wps == 4 ? 2 : 1); ++fp) {
          size_t nvec = fp ? vec_big : vec_l2; int iters;
          Job j{0, (bool)wr, Srcs{}, Dsts{}};
          j.s.p[0] = g_buf[1]; j.s.n = 1; j.d.p[0] = g_buf[1]; j.d.n = 1;
          auto ms = run_jobs({j}, nvec, U, nsm, wps, 1.0, reps, &iters);
          emit_bw(nm, 0, 1, nsm, wps, U, nvec * 16, iters, ms[0], 1);
        }
      }
    }
    // 5/6. all-to-all: every device reads (writes) all peers, warps round-robin over peers
    for (int wr = 0; wr < 2; ++wr) {
      const char* nm = wr ? "a2a_write" : "a2a_read";
      if (!(only == "all" || only == nm)) continue;
      for (int nsm : {16, 32, 64, 96, 128, g_nsm}) for (int wps : {2, 4, 8}) for (int U : {2, 4, 8}) {
        std::vector<Job> jobs;
        for (int d = 0; d < g_ndev; ++d) {
          Job j{d, (bool)wr, Srcs{}, Dsts{}}; int k = 0;
          for (int e = 1; e < g_ndev; ++e) { int q = (d + e) % g_ndev; j.s.p[k] = g_buf[q]; j.d.p[k] = g_buf[q] + (vec_l2 * (d + 1)); ++k; }
          j.s.n = k; j.d.n = k; jobs.push_back(j);
        }
        int iters; auto ms = run_jobs(jobs, vec_l2, U, nsm, wps, 1.0, reps, &iters);
        for (int d = 0; d < g_ndev; ++d) emit_bw(nm, d, -1, nsm, wps, U, vec_l2 * 16, iters, ms[d], g_ndev - 1);
      }
    }
    // 7. latency: local HBM and peer, cold first touch (stride 64 KiB over 1.5 GiB), one thread
    if (only == "all" || only == "lat") {
      // big chain: 24000 nodes x 64 KiB stride = 1.5 GiB (> L2, cold HBM); small: 2048 nodes x 4 KiB = 8 MiB (L2-resident)
      struct C { size_t stride, nodes; const char* tag; };
      for (C c : {C{65536 / 8, 24000, "hbm_cold"}, C{4096 / 8, 2048, "l2_warm"}}) {
        std::vector<size_t> perm(c.nodes); for (size_t i = 0; i < c.nodes; ++i) perm[i] = i;
        srand(12345); for (size_t i = c.nodes - 1; i > 0; --i) std::swap(perm[i], perm[rand() % (i + 1)]);
        std::vector<unsigned long long> idx(c.nodes), val(c.nodes);
        for (size_t i = 0; i < c.nodes; ++i) { idx[i] = perm[i] * c.stride; val[i] = perm[(i + 1) % c.nodes] * c.stride; }
        for (int tgt = 0; tgt < 2; ++tgt) {
          unsigned long long* chain = (unsigned long long*)g_buf[tgt];
          CK(cudaSetDevice(tgt));
          for (size_t i = 0; i < c.nodes; ++i) CK(cudaMemcpy(chain + idx[i], &val[i], 8, cudaMemcpyHostToDevice));
          CK(cudaDeviceSynchronize());
          CK(cudaSetDevice(0)); unsigned long long* out; CK(cudaMalloc(&out, 16));
          int hops = (int)std::min<size_t>(20000, c.nodes);
          unsigned long long ho[2];
          chase_kernel<<<1, 1>>>(chain, (unsigned long long)idx[0], hops, out); CK(cudaDeviceSynchronize());
          CK(cudaMemcpy(ho, out, 16, cudaMemcpyDeviceToHost)); double first = ho[0] / (double)hops;
          chase_kernel<<<1, 1>>>(chain, (unsigned long long)idx[0], hops, out); CK(cudaDeviceSynchronize());
          CK(cudaMemcpy(ho, out, 16, cudaMemcpyDeviceToHost)); double second = ho[0] / (double)hops;
          printf("{\"test\":\"lat\",\"chain\":\"%s\",\"target\":\"%s\",\"hops\":%d,\"ns_per_hop_first_pass\":%.1f,\"ns_per_hop_second_pass\":%.1f}\n",
                 c.tag, tgt ? "peer" : "local", hops, first, second);
          fflush(stdout); CK(cudaFree(out));
        }
      }
    }
    // 8. flag ping-pong dev0 <-> dev1 (one-way = RTT/2)
    if (only == "all" || only == "flag") {
      int* f0; int* f1; unsigned long long *o0, *o1;
      CK(cudaSetDevice(0)); CK(cudaMalloc(&f0, 256)); CK(cudaMemset(f0, 0, 256)); CK(cudaMalloc(&o0, 16));
      CK(cudaSetDevice(1)); CK(cudaMalloc(&f1, 256)); CK(cudaMemset(f1, 0, 256)); CK(cudaMalloc(&o1, 16));
      for (int rep = 0; rep < 3; ++rep) {
        CK(cudaSetDevice(0)); CK(cudaMemset(f0, 0, 4)); CK(cudaSetDevice(1)); CK(cudaMemset(f1, 0, 4));
        CK(cudaSetDevice(0)); CK(cudaDeviceSynchronize()); CK(cudaSetDevice(1)); CK(cudaDeviceSynchronize());
        const int iters = 20000;
        CK(cudaSetDevice(1)); pingpong<<<1, 1>>>(f1, f0, iters, 0, o1);
        CK(cudaSetDevice(0)); pingpong<<<1, 1>>>(f0, f1, iters, 1, o0);
        CK(cudaSetDevice(0)); CK(cudaDeviceSynchronize()); CK(cudaSetDevice(1)); CK(cudaDeviceSynchronize());
        unsigned long long t; CK(cudaSetDevice(0)); CK(cudaMemcpy(&t, o0, 8, cudaMemcpyDeviceToHost));
        printf("{\"test\":\"flag\",\"rep\":%d,\"rtt_ns\":%.1f,\"one_way_ns\":%.1f}\n", rep, t / (double)iters, t / (2.0 * iters));
        fflush(stdout);
      }
    }
  }
  return 0;
}
