# Phase 3 Financial Statistical Analysis — phase3_v1

本研究已執行金融統計診斷、訓練期特徵篩選、三個 chronological inner windows、三個既有 outer folds 的完整模型比較。正式模型、11/17 原始輸出與 submission 的 SHA-256 均維持不變。

**這些 outer dates 已在先前研究曝光，只是 development diagnostics；不是新的獨立 Final Test。** 最高歷史分數不能據此部署。候選、失敗 fits、全部 inner trials、每日分數與每折結果均保留。未使用 11/17 真實標籤，未強制方向比例。

## 資料、切分與推論範圍

- 固定 C Freshness feature cache：`artifacts/feature_cache/6bd41a73dcdfed52a5750ddc521f596817f685a55a4638841aae31e596535b90.pkl`；SHA-256 `177c7d7984539ba8c53e7168b8ba16c77969341f4120973dae92e7364279a3d1`。
- 1668 個日期、166800 個股票日期輸入、100 股；906 個候選數值 Features。目標為原始 adjusted close/open 的 intraday return，沒有填補 Labels。
- 沿用 2024、2025、2026 至 11/16 三個 outer folds，評分共同 683 個完整交易日、34150 筆 Top50。每年起點訓練一次，infer 時只能取得已公布歷史 Labels。新增候選必須完成三個 inner windows 才能選參數。Current ElasticNet C是先前凍結control，保留原本2 trials/單一60日inner的結果，不事後重選或偽裝成新三窗口程序。內層為截止前最後三段各40個候選交易日，缺標籤日期不評分；實際起迄和筆數在 inner_trials CSV。
- 預設504交易日訓練；另以同一 Ridge 比較126/252/504/756/expanding與半衰期126 recency。不做全模型全窗口笛卡兒積。
- imputation、scaling、variance filtering、dedup、statistical selection、PCA、spline knots、quantile cutpoints 在每個訓練區間重新 fit。全歷史 EDA 僅供描述，沒有用其全期 q-value 直接選 inner Features。
- 日期為推論單位：每日先將同日股票合成 Score；HAC lag10、95% moving-block bootstrap（block10、1000 replicates、seed42），保留同日橫截面相依性。每日相等50股，因此 mean daily score 等於 pooled official score。ICIR=每日 rank IC 的平均/樣本標準差，不年化。全域共同特徵的市場檢定只用日期，不把100份重複值當獨立樣本。
- 數值cache為float32以控制RAM，目標與Score計算float64；fit dtype由library與preprocessing決定，Ridge+onehot為float64，market Ridge/OLS等可能為float32。原manifest的「所有fitters都float64」描述已以precision_manifest_correction.json更正，原檔保留。model_numeric_dtypes.csv列出實際係數dtype；沒有做完整精度敏感度實驗，不能將數值差異當成已證實的表現原因。
- 配對差分同一日期；模型多重比較另給 HAC p、BH/BY q。本階段block10與先前診斷block5不同，因此CI端點可能不同，Score本身保持一致。Bootstrap CI 不是 search-adjusted CI；即使 q 顯著，也不能消除資料已曝光造成的選模偏誤。
- 固定當前 Top50/Top100，沒有歷史成分名單，**無法排除 survivorship bias**。企業行動調整版本與 bootstrap 前實際發布時點未知；沿用保守延遲，不能聲稱已還原真正歷史 PIT。原始期間缺失與交易日曆估計限制見既有 protocol。

## 1. Target、時間序列與 Top100 適用性

| universe | rows | mean | median | std | skew | excess_kurtosis | positive_ratio | zero_ratio | daily_mean_ci_low | daily_mean_ci_high |
|---|---|---|---|---|---|---|---|---|---|---|
| Top50 | 83374 | -0.00034380984 | 0 | 0.019423864 | 0.13950898 | 5.2538596 | 0.45039221 | 0.077302276 | -0.00067052833 | 1.5953845e-05 |
| Top100 | 166746 | -0.00077199566 | 0 | 0.021339482 | 0.1829735 | 4.2109895 | 0.43987262 | 0.070898252 | -0.0010960396 | -0.00038550725 |
| Additional50 | 83372 | -0.0012001918 | -0.0012322864 | 0.023088982 | 0.22211318 | 3.3961207 | 0.42935278 | 0.064494075 | -0.0015779503 | -0.00077112982 |

Top50 全期平均偏負，但其日期 bootstrap CI 是否跨零須依上表判讀，不能將負均值直接當永久結構。額外50股相對Top50的配對每日平均差：

| comparison | mean | se | low | high | p | n |
|---|---|---|---|---|---|---|
| Additional50-Top50 daily mean | -0.0008721734 | 0.00011937236 | -0.0011061432 | -0.00063820356 | 2.7454586e-13 | 1642 |

額外股票有不同報酬與風險分布，不能默認可交換；`ridge_top50_only` 與 Top100 Ridge 比較提供模型層面的證據，尚無歷史成分清單或產業資料來識別成因。極端值保留，未刪除或事後 winsorize；heavy tails 表現為上表正的 excess kurtosis。

市場 AR(1)、ARCH（不同檢定可能使用不同有效樣本）：

| period | ar1_effect | ar1_low | ar1_high | ar1_p | arch_aux_r2 | arch_p | contiguous_n |
|---|---|---|---|---|---|---|---|
| all_history | -0.048986757 | -0.12705044 | 0.029076925 | 0.21872612 | 0.13470461 | 2.8707248e-11 | 437 |

AR1 effect 使用所有相鄰且都有有效值的日期對；ACF/PACF、ADF/KPSS、Ljung-Box/ARCH 使用最長連續有效區段（all-history market僅上表 contiguous_n），沒有填補 Labels。完整每股/每年結果在 time_series_tests.csv，不能把長期平均負報酬、波動叢聚或 ARCH 顯著當成可預測方向。ADF/KPSS 與可預測性也不是等價命題。AR1 CI 跨零顯示單一均值回復訊號不穩健，實用價值由共同 OOS 模型比較判斷。

## 2. 哪些 Features 有訊號，哪些是冗餘？

以日期 HAC/FDR 檢定，全期 time-series BY q<0.05 有 0 個，market daily BY q<0.05 有 0 個。橫截面 IC 排序如下；全期描述顯著不代表是獨立驗證後的可交易訊號：

| feature | mean_ic | ic_std | icir | n_dates | ci_low | ci_high | q_by |
|---|---|---|---|---|---|---|---|
| price__volatility_60 | -0.075749135 | 0.31537696 | -0.24018601 | 1595 | -0.089653319 | -0.061844951 | 3.4508107e-23 |
| technical__atr | -0.073715434 | 0.31246193 | -0.23591813 | 1641 | -0.087426259 | -0.060004609 | 5.1527369e-23 |
| price__range | -0.062638525 | 0.26668995 | -0.23487396 | 1654 | -0.074269879 | -0.051007171 | 5.1527369e-23 |
| price__volatility_40 | -0.073784956 | 0.31265204 | -0.23599704 | 1615 | -0.087566203 | -0.06000371 | 5.5537971e-23 |
| technical__ATR_latest_valid | -0.066937372 | 0.28811069 | -0.23233214 | 1652 | -0.079453112 | -0.054421632 | 5.5537971e-23 |
| price__volatility_20 | -0.071604279 | 0.30611036 | -0.23391655 | 1635 | -0.085068812 | -0.058139746 | 7.4157887e-23 |
| cross__volatility_rank | -0.071604279 | 0.30611036 | -0.23391655 | 1635 | -0.085068812 | -0.058139746 | 7.4157887e-23 |
| price__volatility_10 | -0.067049638 | 0.29130142 | -0.23017271 | 1644 | -0.079731651 | -0.054367625 | 1.2272925e-22 |
| volume__average_trade_size | 0.055470439 | 0.2508697 | 0.22111255 | 1652 | 0.044525273 | 0.066415605 | 8.8549144e-21 |
| price__volatility_5 | -0.059391372 | 0.2713446 | -0.21887803 | 1649 | -0.071151774 | -0.04763097 | 1.132825e-20 |
| technical__BBANDS_upper_latest_valid | -0.055108109 | 0.26553129 | -0.20753904 | 1652 | -0.066628105 | -0.043588113 | 1.6648159e-18 |
| technical__SMA_latest_valid | -0.054377891 | 0.26483086 | -0.20533064 | 1652 | -0.065867478 | -0.042888304 | 3.6089825e-18 |

同日r與epsilon的橫截面排序完全相同，因此CS IC本身不能證明可預測共同市場方向。波動率/ATR 類的負 rank IC 相對突出；可能包含個股持續風險差異或靜態股票效果，不能直接解讀成因果。feature_stability.csv 保留逐年正負與 BY 顯著年份；feature_statistics.csv 同時列 within-stock Pearson/Spearman、residual correlation、日期市場相關與 MI。MI 只用第一個 outer train 的日期平衡子樣本，沒有可用的 cluster-valid p-value，不以 MI 大小宣稱顯著。

Freshness metadata 716 欄，其中 reference train constant 348、near-constant 348。全部 906 欄中 constant 351。reference train nonconstant=555、相關去重後=199、effective rank=18.9552。高度冗餘不表示可忽略監控；新型 missingness 在 historical bootstrap 缺乏變化，歷史評估無法確認其未來預測力。freshness_distribution_shift.csv另外對照各年度與11/17實際early snapshot的age/missingness；train的保守延遲與當前已取得版本可能形成資訊年齡的分布差異，不能默認訓練常數會在未來保持常數。

五種 feature profiles（各 outer train 欄數，inner 仍獨立重 fit）：

| fold | profile | features |
|---|---|---|
| 0 | dedup | 199 |
| 0 | finance | 43 |
| 0 | full | 906 |
| 0 | pca | 199 |
| 0 | statistical | 30 |
| 1 | dedup | 195 |
| 1 | finance | 43 |
| 1 | full | 906 |
| 1 | pca | 195 |
| 1 | statistical | 40 |
| 2 | dedup | 199 |
| 2 | finance | 43 |
| 2 | full | 906 |
| 2 | pca | 199 |
| 2 | statistical | 40 |

Statistical profile 使用各自 training 的日期clustered pooled association BY≤0.10 且2/3段同號（這個screen不是純within-stock TS，不能與上面的TS diagnostic混稱），或 CS rank-IC BY≤0.10 且3/3段同號，最多40欄；沒有候選時明確 fallback 至預先定義 finance。不是使用全歷史 EDA q-value。PCA比較用 train去重數值的10 components。VIF只對金融精簡集合估計，未對奇異完整矩陣謊稱可識別的 VIF。

分位數結果在 feature_quantile_results.csv：每折訓練切點與 direction、各 bin 的未知後續平均 return、上漲率、絕對 return、bucket score、日期 bootstrap CI、對全折 score 的加總 contribution。quantile_shapes.csv 僅描述訓練 bin曲率/斜率變化；沒有將視覺 U型或 threshold 宣稱成正式顯著。

## 3. 為何原 ElasticNet 只剩四個係數？

直接重建原模型同一訓練矩陣：alpha_max=0.002406329445，現有alpha/alpha_max=0.6526（約65.3%），n=50386，label cutoff=2026-11-17 00:00:00。原模型 alpha=0.001570297088、l1_ratio=0.588792635777，作用於約百分點尺度 Target；標準化後 X 與微弱 Target covariance 尺度接近懲罰門檻。高共線性、原始 Target 尺度與 L1 soft thresholding 一起造成稀疏，四個非零不是程式壞掉的證據。原診斷的 raw predictions 有50個不同負值，非字面常數。

新實驗每個 training fit 依 alpha_max=max(abs(X_centered.T@y_centered))/n/l1_ratio，測試1、0.1、0.01倍，l1_ratio=0.2/0.6/1（1=Lasso）。alpha_max 所在全零解有自動化測試。原尺度、scaled-y及完整feature舊式stock encoding各自是獨立候選，scaled-y最後逆轉成return；不能把相同數字alpha當跨尺度同等懲罰。nonzero增加或方向較平均不是選模目標。

regularization_path.csv 含每折 train/inner/OOS Score、alpha_max、實際alpha、nonzero、prediction std、all-up/down、dual gap與迭代數。regularization_all_trials.csv保留內層與外層路徑；coefficient_paths.csv及圖保留係數。max_iter/tolerance與 convergence warnings 在 checkpoint/inner-trial logs，未掩蓋不收斂結果。

## 4. 模型比較：完整共同日期結果

61 個完整模型/策略（含5 baselines、原Current C、inner-selected policy）；outer失敗 0 筆，完整失敗記錄保留。最高點估計 `ridge_statistical` Score=0.000921295，Accuracy=52.0176%，Daily SD=0.005518。這是已曝光歷史排序，**不是部署選擇**。Accuracy最高值為55.4788%，Always-Down與alpha_max全零ElasticNet等多個候選平手；Score最高的Ridge Accuracy較低。不能由Accuracy高低推論Score優劣。

| model | score | accuracy | daily_std | positive_day_ratio | all_down_ratio | all_up_ratio | max_drawdown | excess_over_always_down | excess_over_current_elastic_C |
|---|---|---|---|---|---|---|---|---|---|
| ridge_statistical | 0.00092129495 | 0.5201757 | 0.0055181144 | 0.5636896 | 0 | 0.0029282577 | 0.054689307 | 0.00042481958 | 0.00017594538 |
| historical_stock_mean | 0.00084367723 | 0.51941435 | 0.0050053777 | 0.58418741 | 0 | 0 | 0.042485152 | 0.00034720186 | 9.8327656e-05 |
| gam_spline | 0.00083276362 | 0.52228404 | 0.0069176467 | 0.55051245 | 0.11127379 | 0.019033675 | 0.074053912 | 0.00033628824 | 8.741404e-05 |
| current_elastic_C | 0.00074534958 | 0.5452123 | 0.007728046 | 0.5124451 | 0.5636896 | 0.010248902 | 0.12740719 | 0.0002488742 | 0 |
| elastic_full_ratio_0.1 | 0.00068931488 | 0.52972182 | 0.007700115 | 0.52855051 | 0.29136164 | 0.019033675 | 0.12740719 | 0.0001928395 | -5.6034701e-05 |
| two_stage_panel_fixed | 0.00063793082 | 0.50029283 | 0.0065603614 | 0.56515373 | 0.030746706 | 0.02489019 | 0.11361659 | 0.00014145544 | -0.00010741876 |
| ridge_dedup | 0.00062637555 | 0.52509517 | 0.0073291924 | 0.52415813 | 0.25036603 | 0.01317716 | 0.11344191 | 0.00012990018 | -0.00011897402 |
| two_stage_factor | 0.00062497844 | 0.50166911 | 0.0077029919 | 0.55636896 | 0.14787701 | 0.10395315 | 0.12973882 | 0.00012850306 | -0.00012037114 |
| two_stage_elastic | 0.00061823884 | 0.50380673 | 0.0075889623 | 0.5431918 | 0.10834553 | 0.079062958 | 0.13635873 | 0.00012176347 | -0.00012711073 |
| two_stage_garch | 0.0006116274 | 0.50266471 | 0.0067534193 | 0.53733529 | 0.033674963 | 0.016105417 | 0.13499177 | 0.00011515203 | -0.00013372217 |
| two_stage_ridge | 0.00060690281 | 0.50468521 | 0.0070823495 | 0.54612006 | 0.043923865 | 0.029282577 | 0.12229006 | 0.00011042743 | -0.00013844677 |
| ridge_full | 0.0005906247 | 0.52518302 | 0.0072594071 | 0.51830161 | 0.2489019 | 0.0058565154 | 0.10396249 | 9.4149319e-05 | -0.00015472488 |
| xgb_classifier_unweighted | 0.00058656247 | 0.55221083 | 0.0083144712 | 0.50805271 | 0.79355783 | 0.010248902 | 0.10620961 | 9.0087091e-05 | -0.00015878711 |
| ridge_pca | 0.0005860184 | 0.50749634 | 0.0059318698 | 0.55197657 | 0.0087847731 | 0.0058565154 | 0.12431433 | 8.954302e-05 | -0.00015933118 |
| huber_finance | 0.00058034288 | 0.51452416 | 0.0072137136 | 0.51390922 | 0.055636896 | 0.0087847731 | 0.10239094 | 8.3867504e-05 | -0.0001650067 |
| ridge_window_126 | 0.0005795473 | 0.51947291 | 0.0070215643 | 0.50658858 | 0.084919473 | 0.016105417 | 0.10777269 | 8.3071925e-05 | -0.00016580227 |
| lgb_classifier_unweighted | 0.00057904106 | 0.55007321 | 0.0083744743 | 0.50951684 | 0.75988287 | 0.019033675 | 0.092072286 | 8.2565685e-05 | -0.00016630851 |
| two_stage_ols | 0.00056132288 | 0.50339678 | 0.0070075992 | 0.54026354 | 0.040995608 | 0.029282577 | 0.15767123 | 6.48475e-05 | -0.0001840267 |
| lgb_classifier_return_raw | 0.0005478979 | 0.50609078 | 0.007721754 | 0.53147877 | 0.20937042 | 0.18448023 | 0.097596105 | 5.1422522e-05 | -0.00019745168 |
| ridge_top50_only | 0.00050671384 | 0.50401171 | 0.0064662957 | 0.54758419 | 0.02489019 | 0.011713031 | 0.098772327 | 1.0238468e-05 | -0.00023863573 |
| inner_selected_phase3 | 0.00050608946 | 0.49891654 | 0.0066684215 | 0.52708638 | 0.011713031 | 0.035139092 | 0.1056529 | 9.61408e-06 | -0.00023926012 |
| two_stage_panel_partial | 0.00050477984 | 0.49800878 | 0.006906503 | 0.54172767 | 0.042459736 | 0.032210835 | 0.139109 | 8.3044614e-06 | -0.00024056974 |
| elastic_full_ratio_0.01 | 0.00050291307 | 0.5243631 | 0.0077141913 | 0.51830161 | 0.3147877 | 0.10980966 | 0.11921183 | 6.4376942e-06 | -0.00024243651 |
| ridge_window_expanding | 0.0004987612 | 0.50775988 | 0.0067933595 | 0.50073206 | 0.080527086 | 0.030746706 | 0.12882414 | 2.285824e-06 | -0.00024658838 |
| always_down | 0.00049647538 | 0.5547877 | 0.0086012432 | 0.50951684 | 1 | 0 | 0.1008655 | 0 | -0.0002488742 |
| elastic_scaled_ratio_1 | 0.00049647538 | 0.5547877 | 0.0086012432 | 0.50951684 | 1 | 0 | 0.1008655 | 0 | -0.0002488742 |
| elastic_full_ratio_1 | 0.00049647538 | 0.5547877 | 0.0086012432 | 0.50951684 | 1 | 0 | 0.1008655 | 0 | -0.0002488742 |
| elastic_finance_l1_0.6_ratio_1 | 0.00049647538 | 0.5547877 | 0.0086012432 | 0.50951684 | 1 | 0 | 0.1008655 | 0 | -0.0002488742 |
| historical_market_mean | 0.00049647538 | 0.5547877 | 0.0086012432 | 0.50951684 | 1 | 0 | 0.1008655 | 0 | -0.0002488742 |
| elastic_finance_l1_0.2_ratio_1 | 0.00049647538 | 0.5547877 | 0.0086012432 | 0.50951684 | 1 | 0 | 0.1008655 | 0 | -0.0002488742 |
| elastic_finance_l1_1_ratio_1 | 0.00049647538 | 0.5547877 | 0.0086012432 | 0.50951684 | 1 | 0 | 0.1008655 | 0 | -0.0002488742 |
| ridge_window_756 | 0.00047423395 | 0.50948755 | 0.0066655233 | 0.51537335 | 0.042459736 | 0.0087847731 | 0.12749281 | -2.2241429e-05 | -0.00027111563 |
| lgb_regression | 0.00047339795 | 0.51540264 | 0.007320043 | 0.51976574 | 0.21229868 | 0.10395315 | 0.11104578 | -2.307743e-05 | -0.00027195163 |
| logistic_unweighted | 0.00047176923 | 0.53279649 | 0.0067235788 | 0.51537335 | 0.027818448 | 0.0087847731 | 0.10627465 | -2.4706149e-05 | -0.00027358035 |
| xgb_classifier_return_raw | 0.00046675359 | 0.51215227 | 0.007692661 | 0.53440703 | 0.18155198 | 0.18301611 | 0.13643455 | -2.9721787e-05 | -0.00027859599 |
| logistic_return_raw | 0.00040168738 | 0.49648609 | 0.006541124 | 0.5431918 | 0.0087847731 | 0.040995608 | 0.089755336 | -9.4787994e-05 | -0.00034366219 |
| elastic_scaled_ratio_0.1 | 0.00038130083 | 0.50471449 | 0.0072017055 | 0.51683748 | 0.083455344 | 0.02489019 | 0.12743535 | -0.00011517454 | -0.00036404874 |
| elastic_finance_l1_0.6_ratio_0.1 | 0.00036309797 | 0.50442167 | 0.0072065534 | 0.51976574 | 0.083455344 | 0.02489019 | 0.13244481 | -0.0001333774 | -0.0003822516 |
| elastic_finance_l1_1_ratio_0.1 | 0.00036309797 | 0.50442167 | 0.0072065534 | 0.51976574 | 0.083455344 | 0.02489019 | 0.13244481 | -0.0001333774 | -0.0003822516 |
| elastic_finance_l1_0.2_ratio_0.1 | 0.00036198199 | 0.5043631 | 0.0072064437 | 0.51976574 | 0.083455344 | 0.02489019 | 0.13322773 | -0.00013449339 | -0.00038336759 |
| ridge_recency_126 | 0.00034148023 | 0.50158126 | 0.0065918115 | 0.52562225 | 0.027818448 | 0.026354319 | 0.086525777 | -0.00015499514 | -0.00040386934 |
| elastic_scaled_ratio_0.01 | 0.00028285141 | 0.49938507 | 0.0067673068 | 0.52562225 | 0.036603221 | 0.026354319 | 0.10275769 | -0.00021362397 | -0.00046249817 |
| elastic_finance_l1_1_ratio_0.01 | 0.00028210119 | 0.4993265 | 0.0067594914 | 0.52708638 | 0.036603221 | 0.026354319 | 0.10275769 | -0.00021437419 | -0.00046324839 |
| elastic_finance_l1_0.6_ratio_0.01 | 0.00028210119 | 0.4993265 | 0.0067594914 | 0.52708638 | 0.036603221 | 0.026354319 | 0.10275769 | -0.00021437419 | -0.00046324839 |
| ridge_window_252 | 0.00028179974 | 0.50518302 | 0.0064033961 | 0.50658858 | 0.023426061 | 0.026354319 | 0.11803685 | -0.00021467564 | -0.00046354984 |
| elastic_finance_l1_0.2_ratio_0.01 | 0.00027934756 | 0.4993265 | 0.0067584146 | 0.52562225 | 0.036603221 | 0.026354319 | 0.10275769 | -0.00021712781 | -0.00046600201 |
| ridge_finance | 0.00027599445 | 0.49830161 | 0.006695968 | 0.51683748 | 0.030746706 | 0.027818448 | 0.10746095 | -0.00022048092 | -0.00046935512 |
| panel_fixed_direct | 0.000273541 | 0.49838946 | 0.0066502571 | 0.51830161 | 0.029282577 | 0.027818448 | 0.10348255 | -0.00022293437 | -0.00047180857 |
| ols_finance | 0.00025033696 | 0.49923865 | 0.007136167 | 0.51683748 | 0.042459736 | 0.033674963 | 0.11178527 | -0.00024613841 | -0.00049501261 |
| panel_partial_direct | 0.0002206729 | 0.49724744 | 0.0069293431 | 0.50805271 | 0.043923865 | 0.033674963 | 0.12502905 | -0.00027580248 | -0.00052467668 |
| bayesian_finance | 0.00021557853 | 0.49926794 | 0.0071666236 | 0.49926794 | 0.057101025 | 0.030746706 | 0.12673838 | -0.00028089685 | -0.00052977105 |
| market_ols | 0.00014157139 | 0.48913616 | 0.0086144159 | 0.50512445 | 0.39531479 | 0.60468521 | 0.19044682 | -0.00035490398 | -0.00060377818 |
| market_bayesian | 0.00010545287 | 0.4917716 | 0.0086149345 | 0.50658858 | 0.41434846 | 0.58565154 | 0.2748518 | -0.00039102251 | -0.00063989671 |
| market_huber | 7.6233489e-05 | 0.48673499 | 0.0086152431 | 0.49926794 | 0.35431918 | 0.64568082 | 0.18559052 | -0.00042024189 | -0.00066911609 |
| market_ridge | 4.8480818e-05 | 0.48855051 | 0.0086154442 | 0.49926794 | 0.39824305 | 0.60175695 | 0.24104863 | -0.00044799456 | -0.00069686876 |
| market_elastic | 3.5137138e-05 | 0.48925329 | 0.0086155091 | 0.49780381 | 0.40556369 | 0.59443631 | 0.24338514 | -0.00046133824 | -0.00071021244 |
| market_logistic | 8.1359035e-06 | 0.49628111 | 0.008615577 | 0.4875549 | 0.50073206 | 0.49926794 | 0.24171109 | -0.00048833947 | -0.00073721367 |
| market_arx | 3.0555035e-06 | 0.49458272 | 0.0086155803 | 0.49633968 | 0.46852123 | 0.53147877 | 0.26147056 | -0.00049341987 | -0.00074229407 |
| market_var | -7.0755698e-06 | 0.53926794 | 0.0086155779 | 0.48316252 | 0.92972182 | 0.070278184 | 0.16451285 | -0.00050355095 | -0.00075242515 |
| last_direction | -4.8625193e-05 | 0.51212299 | 0.0052113059 | 0.50512445 | 0 | 0 | 0.13303278 | -0.00054510057 | -0.00079397477 |
| always_up | -0.00049647538 | 0.4452123 | 0.0086012432 | 0.49048316 | 0 | 1 | 0.359224 | -0.00099295075 | -0.001241825 |

Current ElasticNet C Score=0.000745350；Always-Down=0.000496475。完整 CSV 亦含平均每日分數、累積分數、bootstrap CI、日期數；所有683日分數與20/60/120日 rolling score 在 daily_scores.csv。累積曲線是每日官方分數加總，最大回撤也在此線性 Score 曲線上，**不是可交易組合複利淨值**。

僅依每折 inner score 在候選之間選擇的策略如下，該策略不讀 outer 分數選winner：

| fold | selected_model | inner_score | params |
|---|---|---|---|
| 0 | two_stage_garch | 0.00090164036 | {'alpha': 1000.0} |
| 1 | ridge_recency_126 | 0.0008730088 | {'alpha': 1000.0} |
| 2 | logistic_return_raw | 0.00095241256 | {'C': 1.0} |

實際inner-selected策略Score=0.000506089，低於Current C，說明本輪增加候選與調參並沒有轉化為可靠的選模增益。策略仍受既有資料與候選設計曝光限制，列入 `inner_selected_phase3` 供診斷，不能宣稱獨立 Final Test。

## 5. 市場方向、個股相對報酬與分解

| model | score | accuracy | daily_std | excess_over_always_down | excess_over_current_elastic_C |
|---|---|---|---|---|---|
| market_ols | 0.00014157139 | 0.48913616 | 0.0086144159 | -0.00035490398 | -0.00060377818 |
| market_bayesian | 0.00010545287 | 0.4917716 | 0.0086149345 | -0.00039102251 | -0.00063989671 |
| market_huber | 7.6233489e-05 | 0.48673499 | 0.0086152431 | -0.00042024189 | -0.00066911609 |
| market_ridge | 4.8480818e-05 | 0.48855051 | 0.0086154442 | -0.00044799456 | -0.00069686876 |
| market_elastic | 3.5137138e-05 | 0.48925329 | 0.0086155091 | -0.00046133824 | -0.00071021244 |
| market_logistic | 8.1359035e-06 | 0.49628111 | 0.008615577 | -0.00048833947 | -0.00073721367 |
| market_arx | 3.0555035e-06 | 0.49458272 | 0.0086155803 | -0.00049341987 | -0.00074229407 |
| market_var | -7.0755698e-06 | 0.53926794 | 0.0086155779 | -0.00050355095 | -0.00075242515 |

| model | score | accuracy | daily_std | excess_over_always_down | excess_over_current_elastic_C |
|---|---|---|---|---|---|
| two_stage_panel_fixed | 0.00063793082 | 0.50029283 | 0.0065603614 | 0.00014145544 | -0.00010741876 |
| two_stage_factor | 0.00062497844 | 0.50166911 | 0.0077029919 | 0.00012850306 | -0.00012037114 |
| two_stage_elastic | 0.00061823884 | 0.50380673 | 0.0075889623 | 0.00012176347 | -0.00012711073 |
| two_stage_garch | 0.0006116274 | 0.50266471 | 0.0067534193 | 0.00011515203 | -0.00013372217 |
| two_stage_ridge | 0.00060690281 | 0.50468521 | 0.0070823495 | 0.00011042743 | -0.00013844677 |
| two_stage_ols | 0.00056132288 | 0.50339678 | 0.0070075992 | 6.48475e-05 | -0.0001840267 |
| two_stage_panel_partial | 0.00050477984 | 0.49800878 | 0.006906503 | 8.3044614e-06 | -0.00024056974 |
| ridge_finance | 0.00027599445 | 0.49830161 | 0.006695968 | -0.00022048092 | -0.00046935512 |
| panel_fixed_direct | 0.000273541 | 0.49838946 | 0.0066502571 | -0.00022293437 | -0.00047180857 |
| ols_finance | 0.00025033696 | 0.49923865 | 0.007136167 | -0.00024613841 | -0.00049501261 |
| panel_partial_direct | 0.0002206729 | 0.49724744 | 0.0069293431 | -0.00027580248 | -0.00052467668 |

市場模型每交易日一筆 Top50等權m_t，residual target一律 r_i,t−m50,t，即使訓練用Top100也不改基準。infer只使用已知X與已公布市場Labels，從未使用當天realized m_t或time fixed effect。Two-stage先預測market及stock residual，再用當天**預測**Top50 residual均值做零均值投影，沒有讀當日Target。固定效果用within-stock去均值Ridge；partial pooling是method-of-moments empirical Bayes收縮，**不是完整ML/REML mixed-effects估計**。Factor residual為train-only PCA+Ridge。無可信產業分類，Sector model未執行。

本輪所有market-only候選的Score點估計都低於Always-Down，市場共同方向沒有呈現可靠增益；股票橫截面排序關係較清楚，但不能據此認定市場方向已被學會。Two-stage Ridge相對direct finance Ridge的點估計提高，仍低於Current C；GARCH的額外改善很小。各項配對CI在specific_model_pairs.csv，不能從單一年度推論分解必然有效。Market-only、direct、two-stage以同一Score比較，市場模型忽略個股異質性，residual IC顯著也不保證能跨越市場方向門檻。VAR僅3維、lag1，對尚未公布日做多步forecast；GARCH(1,1)只作條件尺度與market feature，不單獨以波動率決定漲跌。

## 6. Weighted Classification 與傳統/非線性方法

| model | score | accuracy | daily_std | excess_over_always_down | excess_over_current_elastic_C |
|---|---|---|---|---|---|
| xgb_classifier_unweighted | 0.00058656247 | 0.55221083 | 0.0083144712 | 9.0087091e-05 | -0.00015878711 |
| lgb_classifier_unweighted | 0.00057904106 | 0.55007321 | 0.0083744743 | 8.2565685e-05 | -0.00016630851 |
| lgb_classifier_return_raw | 0.0005478979 | 0.50609078 | 0.007721754 | 5.1422522e-05 | -0.00019745168 |
| logistic_unweighted | 0.00047176923 | 0.53279649 | 0.0067235788 | -2.4706149e-05 | -0.00027358035 |
| xgb_classifier_return_raw | 0.00046675359 | 0.51215227 | 0.007692661 | -2.9721787e-05 | -0.00027859599 |
| logistic_return_raw | 0.00040168738 | 0.49648609 | 0.006541124 | -9.4787994e-05 | -0.00034366219 |
| market_logistic | 8.1359035e-06 | 0.49628111 | 0.008615577 | -0.00048833947 | -0.00073721367 |

官方Score=mean(abs(r))−2×mean(abs(r)×方向錯誤)，零報酬貢獻0。樣本權重直接為 abs(original return)，只在fit使用，未clipping、未normalization、未加floor。Weighted classifier的數值不是一般上漲機率；分類門檻0.5，return regression門檻0。Market logistic以訓練正負報酬幅度轉成expected-return單位，再用0門檻，避免誤用0.5。C值需獨立inner選擇，未把權重比例與正則化互動忽略。

本輪三種raw-weighted分類器的整體Score點估計均低於其unweighted版本，未呈現提高官方Score的證據；這不等於已證明加權方法必然有害，配對CI亦須考慮。

| model | control | excess_score | ci_low | ci_high | hac_p | days | q_bh | q_by |
|---|---|---|---|---|---|---|---|---|
| logistic_return_raw | logistic_unweighted | -7.0081845e-05 | -0.0004479726 | 0.00030474597 | 0.71206542 | 683 | 0.91551268 | 1 |
| lgb_classifier_return_raw | lgb_classifier_unweighted | -3.1143163e-05 | -0.00070215972 | 0.00064960367 | 0.92662069 | 683 | 0.93955124 | 1 |
| xgb_classifier_return_raw | xgb_classifier_unweighted | -0.00011980888 | -0.00062202085 | 0.00049022713 | 0.68159206 | 683 | 0.91551268 | 1 |

一般/weighted Logistic、LightGBM、CPU XGBoost，以及 Ridge、Lasso/ElasticNet、Bayesian、OLS、Huber、GAM spline、LGB regression 均按共同日期列入完整表。GAM為訓練分位數knots的加性B-splines+Ridge，沒有宣稱使用未執行的專用GAM套件。模型有效與否依Score/CI，不由傳統或ML名稱決定。

## 7. 訓練窗口、資訊限制與可確認的超額分數

| model | score | accuracy | daily_std | excess_over_always_down | excess_over_current_elastic_C |
|---|---|---|---|---|---|
| ridge_window_126 | 0.0005795473 | 0.51947291 | 0.0070215643 | 8.3071925e-05 | -0.00016580227 |
| ridge_top50_only | 0.00050671384 | 0.50401171 | 0.0064662957 | 1.0238468e-05 | -0.00023863573 |
| ridge_window_expanding | 0.0004987612 | 0.50775988 | 0.0067933595 | 2.285824e-06 | -0.00024658838 |
| ridge_window_756 | 0.00047423395 | 0.50948755 | 0.0066655233 | -2.2241429e-05 | -0.00027111563 |
| ridge_recency_126 | 0.00034148023 | 0.50158126 | 0.0065918115 | -0.00015499514 | -0.00040386934 |
| ridge_window_252 | 0.00028179974 | 0.50518302 | 0.0064033961 | -0.00021467564 | -0.00046354984 |
| ridge_finance | 0.00027599445 | 0.49830161 | 0.006695968 | -0.00022048092 | -0.00046935512 |

每年結果 model_year_results.csv、各模型regime結果 model_regime_results.csv；regime用當時已知lagged市場Features：pre2024用截至前一日的expanding median（至少60筆），2024以後固定pre2024門檻，未知值明確保留unknown；年度/月度target及rolling分布完整保留。短窗口 vs長窗口/recency結果可提示漂移，但同時混雜估計誤差與股票組成，不能只憑表現識別因果。

同時對兩個baseline「配對95% MBB下限>0且BY q<0.05」的歷史候選：無。此為未完全修正研究設計曝光的探索性證據；實際部署仍需新的prospective日期。完整每個候選對兩個baseline的差、CI、HAC p與BH/BY q見 paired_score_differences.csv。

Accuracy限制不能歸因單一因素：正則化確實收縮但降低懲罰不必然提高Score；TS/market顯著訊號少顯示可辨識資訊弱；Top50/額外50分布不同、逐年Score與lagged regime顯示潛在漂移。歷史下載快照與provider發布定義缺失，無法將資訊不足、非平穩性、未校準模型或資料版本效果分開識別。

## 8. Early vs final snapshot 與 provider date

已存 8 次實際預測輸入，時段統計：{'early': 8}。去重snapshot_id後才代表不同input版本；重複跑相同檔案不等於美股更新。沒有06:00/08:30實際版本就沒有early/final配對Score，**沒有補造任何歷史時間快照**。

重要可用性疑點：早期input的 ^GSPC/__ret_1 source_date=2026-11-16，但取得時間在台北11/17約02:37–03:18。如果provider date代表美東交易日的**最終收盤值**，11/16 16:00 ET=台北11/17 05:00，早期當下尚未完成；若它是台北日期、即時行情或其他供應商定義則需來源規格確認。這是條件性風險，不能直接斷言某筆是已公布最終收盤或資料錯誤。NYSE一般核心交易時間至16:00 ET，當日非其列示假日，依[NYSE官方交易時間](https://www.nyse.com/trade/hours-calendars)及zoneinfo時區換算。

provider_date_audit.csv保留input值、source date、實際as_of與條件假設。**first_seen證明檔案已取得，不保證provider欄位真實發布定義。** 目前相關research shadows deployment_eligible=false；正式原模型不動，不能把這批資料當已通過完整可用性認證。

## 9. Shadow、部署條件、Ensemble及H200後續

已保存research shadow metadata 2 份（原始預定5模型，以及看過development diagnostics後才提出的2個探索候選分開保存）；沒有新標籤時沒有prospective評估結果。協定receipt在11/17收盤後實際記錄，future evidence最早自11/18起；不可把本次18點之後訓練的模型說成凌晨已完成的預測。候選固定為 Ridge finance、較弱正則化EN、raw-weighted Logistic、market ARX、two-stage partial pooling，參數只由當前可用的三個inner windows選擇。11/17 shadow是回溯pipeline檢查，不是新的未曝光測試。額外Ridge statistical與GAM cohort明確標記post-hoc discovery，沒有將它們偽裝成原始預註冊候選；另凍結prospective_protocol_exploratory.json與實際timestamp receipt，未來BY比較須同時涵蓋全部7模型。

預先凍結 prospective_protocol.json：從協定實際記錄後下一交易日起，收集early/post-US/final實際配對快照；至少120個完整配對日期一次性分析，10日block bootstrap、10000replicates、BY修正；要求對Always-Down與凍結Current C的超額下限均>0、兩個60日半段均為正、品質與可重現性檢查通過、provider定義確認，再人工審核，不自動部署。失敗快照與漏日也要完整報告，不能只刪掉不利日。

最值得觀察的歷史候選為 **Ridge statistical**：30–40個訓練期篩選Features，Score=0.000921295、daily SD=0.005518，相對Current C的較低波動與較高點估計值得追蹤，但兩個配對CI仍跨零；GAM為第二個探索候選。不能因為歷史排序較高就取代目前模型。研究建議是保留這兩個明確標記探索性的候選，以及**原先內層選擇候選**做shadow，以完整paired excess證據決定是否值得部署，並先補可驗證的盤前資料。下一步ensemble可預先固定market+residual模型與direct模型的return平均，或以training-only nested stacking學權重；本輪沒有選取outer表現最好的混合比例，也未實際訓練ensemble，避免增加選模偏誤。

H200優先順序：先同資料/切分重現CPU baseline；確認timestamp與新增真實snapshot後，小型GPU XGBoost；再比較有明確lag/availability mask的多股joint與小型時序網路。只在inner score有可重現增益時增加預算。目前安裝的是CPU wheel；H200需在獨立環境改裝GPU支援的XGBoost並另存環境鎖，單改device不足，見[XGBoost官方安裝文件](https://xgboost.readthedocs.io/en/stable/install.html)。PyTorch、深度神經網路、GPU HPO與H200速度測試**尚未執行**，不宣稱GPU天然改善可預測性。

## 10. 可重現、運算與GitHub

見 [執行與遷移文件](../../../docs/STATISTICAL_RESEARCH.md)。命令：`.venv/bin/python -m src.statistical_research --stage A` 至 `G`；獨立config、來源hash、原碼archive、每fit checkpoint保留。runtime_summary.csv記錄實際時間（含中斷事件），experiment_metadata.json記錄版本/RAM/production hashes。Stage D曾因rowwise baseline效能中斷，Stage E亦先中斷以將重複的Top50 membership計算移至日期迴圈外（逐值等價測試），自動串接曾啟動Stage F後立即中斷，待E完整完成才重跑F。所有中斷事件與重用清單均保留；與NumPy等價實作有逐值測試；checkpoint_equivalence_reuse.json列出只重用未改估計器的inner fits，原始checkpoint仍保留。外層重新運算，沒有用分數更改方向。最後亦修正新EDA中pre2024 regime不可使用整段參考期門檻的問題，並加入未來變動不影響過去regime的測試；重跑EDA，不改任何模型分數。修正時Pandas read-only array錯誤的失敗事件亦如實保留。

Git audit：已有 205 個dataset/submission等敏感或大型檔被Git追蹤、約88.9 MiB。新增ignore無法移除既有history，**不要直接push目前repository**。未刪除、untrack或改寫history；應建立經審核的source-only export並私下搬資料。報告本身也可能含競賽摘要/機器路徑，公開前須審核授權。

本輪沒有可信產業分類、沒有真正歷史下載快照、沒有06/08:30配對、沒有未曝光final labels、未做完整MixedLM、未做所有模型×窗口×參數笛卡兒積、未執行大型深度學習。這些是明確限制，未用空白結果冒充完成。

## 圖表與完整輸出

![Target distribution](return_distribution.png)
![ACF PACF](acf_pacf.png)
![Correlation and PCA](redundancy_pca.png)
![Rolling IC and quantile](ic_quantile.png)
![ElasticNet path](elastic_coefficient_path.png)
![All model scores](model_score_comparison.png)
![Daily and cumulative score](cumulative_daily_score.png)
![Rolling score](rolling_score_comparison.png)

所有指定CSV均在本目錄。inner_trials_D/E/F.csv保留全部搜尋結果；fold_results.csv保留所有outer folds及失敗；完整OOF逐股預測在isolated artifacts `oof_predictions.pkl`，不放Git。測試結果另存 `test_results.txt` / `tests.xml`。Production hash核對見production_integrity.json；verify_statistical_research.py核對全部共同日期、828 inner fits與177 outer fits。另以 `.venv/bin/python -m src.statistical_research.replay` 對七個已保存native模型做不重訓的實際snapshot重播，結果見shadow_replay_verification.json（native重複逐值一致、CSV容差1e-12與方向/順序完全一致）。
