# Conservative walk-forward research

All 3 outer folds and 50 target stocks are included. Models train on Top100, using only labels passing availability cutoff. Hyperparameters use an earlier 60-day inner split. Daily/cumulative scores follow the official linear return objective. The inner_selected policy chooses the deployable recipe using only inner data. Outer leaderboard winners are descriptive.

         model     score  mean_daily_score  cumulative_score  accuracy  daily_std  daily_median  positive_day_ratio  worst_day  days  rows    ci_low  ci_high  auc
      ensemble  0.000682          0.000682          0.465860  0.539795   0.007679      0.000413            0.524158  -0.036564   683 34150  0.000112 0.001162 None
       elastic  0.000680          0.000680          0.464206  0.543895   0.007802      0.000234            0.516837  -0.037742   683 34150  0.000076 0.001192 None
         ridge  0.000626          0.000626          0.427484  0.535813   0.007504      0.000194            0.516837  -0.036370   683 34150  0.000064 0.001104 None
 lgb_regressor  0.000582          0.000582          0.397373  0.532064   0.007903      0.000171            0.506589  -0.038438   683 34150 -0.000029 0.001054 None
   always_down  0.000496          0.000496          0.339093  0.554788   0.008601      0.000116            0.509517  -0.051099   683 34150 -0.000130 0.000991 None
inner_selected  0.000335          0.000335          0.228527  0.516193   0.007979      0.000041            0.500732  -0.036370   683 34150 -0.000261 0.000887 None
     always_up -0.000496         -0.000496         -0.339093  0.445212   0.008601     -0.000116            0.490483  -0.045772   683 34150 -0.000991 0.000130 None

95% confidence intervals use moving blocks of 5 trading dates. Paired excess CIs compare always-down on identical dates. Historical publication times and adjusted-price vintages are absent; delays are assumptions, not proof of historical availability. Earlier work inspected these periods, so this report cannot establish independent future superiority. A positive average alone does not prove a stable edge. External data is disabled.
