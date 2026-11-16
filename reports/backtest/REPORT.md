# Conservative walk-forward research

All 3 outer folds and 50 target stocks are included. Models train on Top100, using only labels passing availability cutoff. Hyperparameters use an earlier 60-day inner split. Daily/cumulative scores follow the official linear return objective. The inner_selected policy chooses the deployable recipe using only inner data. Outer leaderboard winners are descriptive.

            model     score  cumulative_score  accuracy  daily_std  daily_median  positive_day_ratio  worst_day  days  rows    ci_low  ci_high      auc
          elastic  0.000748          0.510672  0.548902   0.007849      0.000329            0.519766  -0.037742   683 34150  0.000160 0.001261      NaN
  extra_regressor  0.000697          0.476390  0.533031   0.007763      0.000479            0.544656  -0.038438   683 34150  0.000067 0.001203      NaN
         logistic  0.000684          0.467185  0.539239   0.007790      0.000299            0.515373  -0.037742   683 34150  0.000061 0.001151 0.510723
weighted_logistic  0.000674          0.460583  0.532943   0.008009      0.000443            0.527086  -0.037742   683 34150  0.000062 0.001145 0.509880
    xgb_regressor  0.000665          0.454042  0.527204   0.007350      0.000125            0.512445  -0.038438   683 34150  0.000085 0.001094      NaN
     rf_regressor  0.000660          0.450732  0.530249   0.007766      0.000199            0.516837  -0.038438   683 34150  0.000065 0.001162      NaN
         ensemble  0.000647          0.441940  0.537950   0.007950      0.000313            0.528551  -0.038438   683 34150  0.000050 0.001128      NaN
            ridge  0.000603          0.411689  0.538126   0.007677      0.000443            0.537335  -0.036370   683 34150  0.000053 0.001093      NaN
 extra_classifier  0.000543          0.371189  0.552211   0.008529      0.000199            0.510981  -0.038438   683 34150 -0.000083 0.001055 0.494498
    lgb_regressor  0.000528          0.360832  0.530600   0.007596      0.000253            0.515373  -0.038438   683 34150 -0.000056 0.000985      NaN
      always_down  0.000496          0.339093  0.554788   0.008601      0.000116            0.509517  -0.051099   683 34150 -0.000130 0.000991      NaN
   cat_classifier  0.000496          0.338934  0.552094   0.008511      0.000109            0.508053  -0.038438   683 34150 -0.000117 0.000998 0.498459
   lgb_classifier  0.000488          0.333223  0.544919   0.008351      0.000109            0.508053  -0.038438   683 34150 -0.000151 0.001009 0.501200
            huber  0.000468          0.319584  0.529956   0.007556      0.000116            0.509517  -0.032000   683 34150 -0.000135 0.000921      NaN
    cat_regressor  0.000435          0.297419  0.527321   0.007655      0.000244            0.519766  -0.038438   683 34150 -0.000195 0.000911      NaN
   inner_selected  0.000430          0.293640  0.534143   0.007904      0.000199            0.524158  -0.038438   683 34150 -0.000192 0.000952      NaN
   xgb_classifier  0.000412          0.281306  0.547145   0.008405      0.000067            0.505124  -0.038438   683 34150 -0.000254 0.000923 0.499763
    rf_classifier  0.000303          0.207103  0.538858   0.008354     -0.000100            0.490483  -0.038438   683 34150 -0.000354 0.000809 0.504404
        always_up -0.000496         -0.339093  0.445212   0.008601     -0.000116            0.490483  -0.045772   683 34150 -0.000991 0.000130      NaN

95% confidence intervals use moving blocks of 5 trading dates. Paired excess CIs compare always-down on identical dates. Historical publication times and adjusted-price vintages are absent; delays are assumptions, not proof of historical availability. Earlier work inspected these periods, so this report cannot establish independent future superiority. A positive average alone does not prove a stable edge. External data is disabled.
