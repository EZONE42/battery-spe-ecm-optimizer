# ECM-SPE Optimizer

> 고분자 전해질(SPE)의 조성을 **막 전도도 하나가 아니라 셀 전체 전압 손실**로 평가하는 Python 연구 패키지
> *Score solid polymer electrolyte compositions by full-cell voltage loss (4-resistance ECM), not membrane conductivity alone.*

[![CI](https://github.com/EZONE42/battery-spe-ecm-optimizer/actions/workflows/ci.yml/badge.svg)](https://github.com/EZONE42/battery-spe-ecm-optimizer/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/Python-3.10%2B-blue)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Data: CC BY 4.0](https://img.shields.io/badge/Data-CC%20BY%204.0-lightgrey.svg)](https://creativecommons.org/licenses/by/4.0/)

---

## 한눈에 보기

| 질문 | 답 |
|---|---|
| 무엇을 하나 | 조성 → 물성(σ, t⁺) → 4대 저항 → 셀 전압 손실(ΔV)로 이어지는 계산 파이프라인 |
| 누구에게 쓸모 있나 | SPE 조성을 고르는 연구자, ML 전도도 예측을 어디까지 믿어도 되는지 알고 싶은 사람 |
| 핵심 결과 | BPE-LiTFSI 15:1, 55 °C, 0.5C에서 **1순위 병목은 농도분극(39.6%)**: 개선 목표는 σ가 아니라 t⁺ |
| 검증 | pytest 22개 · GitHub Actions(Python 3.10/3.11) · `results/*.csv` 회귀 테스트 · MATLAB 교차 계산 |
| 데이터 | KIT Zenodo 7428858, MIT CheMixHub(16,009행 · 217편), Pesko 2017 |

## 왜 만들었나

| 기존 접근의 빈틈 | 이 패키지의 처리 |
|---|---|
| 막의 σ가 가장 높은 조성을 고른다 | 막 · 양극 다공 경로(TLM) · 농도분극 · 계면, **4대 저항의 합**으로 조성을 채점 |
| 농도분극은 EIS에 안 보인다 | Bruce–Vincent t⁺로 R_conc ≈ R_m(1/t⁺ − 1)를 계산해 직류 조건 손실에 포함 |
| ML 예측을 어디까지 믿을지 모른다 | 물질 계열을 통째로 빼고 예측해(group-out) **신뢰 경계**를 수치로 제시 |

## 빠른 시작

```bash
git clone https://github.com/EZONE42/battery-spe-ecm-optimizer.git
cd battery-spe-ecm-optimizer
pip install -e ".[dev]"
```

```bash
ecm-spe report         # 4대 저항 분해와 병목 출력 (아래 예시)
ecm-spe optimize       # EO:Li 비율 스윕 (25 °C · 60 °C 최적 조성)
ecm-spe transference   # Bruce–Vincent t⁺와 계면 저항 계산
pytest -q              # 22 passed
```

`ecm-spe optimize --help`로 분리막 두께(`--L-sep`), 양극 두께(`--L-cath`), 전류밀도(`--current-density`), t⁺(`--t-plus`) 등을 바꿀 수 있습니다.

## 입력 → 출력 예시

`ecm-spe report` (KIT BPE-LiTFSI, EO:Li 15:1, 55 °C, 0.5C, 분리막 30 µm, t⁺ 0.147)

```text
Membrane Bulk Resistance   (R_sep) :  49.18 Ω·cm² ( 6.8%)
Cathode Porous TLM         (R_cath): 270.19 Ω·cm² (37.4%)
Concentration Polarization (R_conc): 285.38 Ω·cm² (39.6%)   ← 1순위 병목
Interfacial Charge Transfer(R_int) : 116.80 Ω·cm² (16.2%)
Total Area-Specific Resistance     : 721.55 Ω·cm²
Total Overpotential Loss (ΔV)      :  1.082 V
```

## 방법

셀 면적비저항을 네 성분으로 나눠 더합니다.

$$\Delta V(x) = i \cdot \left[ R_{\text{m}}(x) + R_{\text{cath}}(x) + R_{\text{conc}}(x) + R_{\text{int}}(x) \right]$$

| 성분 | 식 | 코드 |
|---|---|---|
| 막 벌크 | $R_m = L_{sep} / \sigma(x, T)$ | `ecm_spe/ecm.py` |
| 양극 다공 경로 (de Levie TLM, Bruggeman) | $R_{cath} = \sqrt{R_{ion} R_{ct}}\,\coth\sqrt{R_{ion}/R_{ct}}$, $\sigma_{eff} = \sigma\varepsilon^{1.5}$ | `ecm_spe/ecm.py` |
| 농도분극 | $R_{conc} \approx R_m (1/t^+ - 1)$ | `ecm_spe/ecm.py` |
| 계면 | Li\|SPE\|Li 대칭셀 반원 지름에서 $R_{int} = R_i A / 2$ | `ecm_spe/transference.py` |

## 결과

### 최적 염 비율 (KIT BPE 실측)
- 5~85 °C 전 구간에서 **EO:Li 15:1**의 σ가 가장 높음 (55 °C: 15:1 = 6.1×10⁻⁵ S/cm, 20:1 = 2.7×10⁻⁵, 10:1 = 3.2×10⁻⁵)
- DSC로 본 원인: 20:1은 냉각 시 결정화, 10:1은 Tg 상승(−53 → −41 °C), 15:1은 비정질 유지와 낮은 Tg

### ML 신뢰 경계 (HistGradientBoosting + RDKit, 계열 제외 검증)

| 바꾼 것 | 예측 대상 | 평균 오차 배수 | 판정 |
|---|---|:---:|---|
| 염 | PEO : LiFSI · LiBETI · LiTfO | **3.7~4.6×** | 탐색에 사용 가능 (LiBETI는 최적 농도 7/8 일치) |
| 고분자 (에테르 골격) | P(EO-MO) : LiTFSI | **2.1×** | 절대값 근접, 경향은 약함 |
| 고분자 (카보네이트) | PEC · PTMC : LiTFSI | **20.7~21.9×** | **사용 불가**: 이온 전도 메커니즘이 다름 |

> 공개 DB로 학습한 모델은 **같은 고분자 골격 안의 염·농도·온도 탐색**에만 쓰고, 새 고분자 계열은 앵커 실험이나 MD 보정을 먼저 거쳐야 합니다. 전체 표: [`results/transfer_results.csv`](results/transfer_results.csv)

## 한계
- 4대 저항 모델은 직렬 합 근사입니다. 저항 사이의 결합(예: 계면 반응이 농도 구배를 바꾸는 효과)은 다루지 않습니다.
- t⁺는 BPE-LiTFSI 15:1, 55 °C 한 조건의 실측값(0.147)을 다른 조건에도 기본값으로 씁니다. 조건별 t⁺가 있으면 `--t-plus`로 넣으세요.
- ML 결과는 공개 DB의 측정 편차를 그대로 안고 있습니다.
- `docs/SPE_Final_Report_Slides_Text_ko.txt`(발표 당시 원문)의 "농도분극 44% · ΔV 0.99 V"는 이전 계산 기준입니다. 현재 코드의 재현값은 39.6% · 1.082 V이며, 테스트가 이 값을 고정합니다.

## 폴더 구성

```text
ecm_spe/      핵심 패키지 (ecm, transference, features, ml, cli)
tests/        pytest 22개 (물리 극한, 회귀, CLI)
results/      재현 기준이 되는 결과 CSV와 그림
notebooks/    재현 튜토리얼 스크립트
matlab/       MATLAB 교차 계산 스크립트
webapp/       결과 인포그래픽 (python -m http.server 8080 → Main.dc.html)
data/         데이터 출처·단위 설명
docs/         계획서·보고서 원문
src/          초기 버전 스크립트 (보관용)
```

## 데이터 출처
- Khudyshkina et al., *Electrochim. Acta* 454, 142421 (2023) — [Zenodo 7428858](https://doi.org/10.5281/zenodo.7428858) (CC BY 4.0)
- Bradford et al., *ACS Cent. Sci.* 9(2), 206 (2023) — [CheMixHub](https://github.com/chemcognition-lab/chemixhub) (CC BY 4.0)
- Pesko et al., *J. Electrochem. Soc.* 164(11), E3569 (2017)

## 인용 · 라이선스
코드는 MIT, 정리한 데이터는 CC BY 4.0입니다. 인용은 저장소의 [`CITATION.cff`](CITATION.cff)(GitHub 오른쪽 "Cite this repository")를 쓰세요.

만든 사람: 이지원 (Jiwon Lee · [@EZONE42](https://github.com/EZONE42))
