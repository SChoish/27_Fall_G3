# GF180MCU 3.3 V TT model used by the SerDes benchmark

`gf180_tt.spice.gz` expands to the 3.3 V four-terminal, typical-corner file used in the previous G3 GF180 sizing work. Its mismatch switches are zero. The same bytes were used for the SerDes port checks. The model is distributed under Apache-2.0 with the upstream notice intact.

- Upstream model `sm141064.ngspice` SHA-256 `73fc67d38747d95ce03f3c2ba5f0a25c98f56a293363a9df4c971a3a28a3dcda`.
- Archived TT extract SHA-256 `87e7e5f6547c975f3280600cf35953769b7daecabbd0a1b3feff48baa5b61514`.
- [GlobalFoundries upstream model at 9f992d5](https://github.com/google/globalfoundries-pdk-libs-gf180mcu_fd_pr/blob/9f992d5a9186d1f7820c58f039c484ad35b2edea/models/ngspice/sm141064.ngspice)

```bash
mkdir -p campaigns/serdes_pdk_models
gzip -dc third_party/gf180_serdes/gf180_tt.spice.gz > campaigns/serdes_pdk_models/gf180_tt.spice
```
