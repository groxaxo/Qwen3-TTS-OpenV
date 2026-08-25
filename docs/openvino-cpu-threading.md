# OpenVINO CPU threading decision

Status: selected configuration
Date: 2026-08-24

## Selection

The server uses `INFERENCE_NUM_THREADS=8` with `ENABLE_HYPER_THREADING=false`.
The host exposes 4 physical cores and 8 logical CPUs. With hyperthreading disabled,
OpenVINO compiled the model subgraphs with 4 effective inference threads.

The service uses port `8768`, the alternate port tested for this deployment. The
previous default port, `8767`, was left out of the selected deployment because the
original service path had a bind conflict during the initial check.

## Benchmark evidence

These were single-request manual runs using the same 49-character English test.
The temporary benchmark processes were not running under the systemd cgroup.

| Configuration | Synthesis | Audio | RTF | Peak RSS | Peak CPU | Effective threads |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Default OpenVINO settings | 20.99 s | 3.84 s | 5.47x | 6,453,104 KiB (~6.15 GiB) | 292% | runtime default |
| 8 requested, hyperthreading off | 13.06 s | 3.68 s | 3.55x | 6,437,200 KiB (~6.14 GiB) | 285% | 4 |
| 8 requested, hyperthreading on | 17.15 s | 3.92 s | 4.37x | ~6.48 million KiB (~6.18 GiB) | 492% | 8 |

The selected configuration reduced synthesis wall time by about 38% versus the
default run. Enabling the extra logical CPUs increased CPU pressure and was about
31% slower than the selected physical-core configuration. RSS was effectively
unchanged, so the speed result is the deciding factor rather than memory savings.

## Resource-limit note

The existing user service has `MemoryMax=6G` and `MemorySwapMax=2G`. The uncapped
manual RSS measurements are close to or above that memory ceiling, so service-level
validation must include a real synthesis request. This change intentionally does
not raise the memory limit. If the cgroup kills the service during synthesis, the
configuration must be treated as not deployable until an explicit resource decision
is made.

## Runtime controls

The server exposes the selected policy as CLI options:

```text
--inference-num-threads 8 --no-enable-hyper-threading
```

The loader applies the properties only to CPU targets and logs the effective
OpenVINO values at startup. GPU and code-predictor device selection remain unchanged.

## Service smoke result

After applying this configuration, the user service started on `8768` with
`loaded: true`, completed a real synthesis request, remained active with zero
restarts, and produced a valid 3.84-second WAV. The systemd cgroup reported
`MemoryPeak=4,295,962,624` bytes (about 4.00 GiB), below the existing 6 GiB limit.
The measured service synthesis time was 18.35 seconds for that request. The service
remains disabled for boot; this change does not enable automatic startup.
