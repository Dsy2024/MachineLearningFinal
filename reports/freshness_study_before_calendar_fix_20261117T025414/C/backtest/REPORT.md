# Conservative walk-forward research

All 3 outer folds and 50 target stocks are included. Models train on Top100, using only labels passing availability cutoff. Hyperparameters use an earlier 60-day inner split. Daily/cumulative scores follow the official linear return objective. The inner_selected policy chooses the deployable recipe using only inner data. Outer leaderboard winners are descriptive.

         model     score  mean_daily_score  cumulative_score  accuracy  daily_std  daily_median  positive_day_ratio  worst_day  days  rows    ci_low  ci_high  auc
       elastic  0.000748          0.000748          0.510788  0.545066   0.007699      0.000313            0.519766  -0.034199   683 34150  0.000169 0.001245 None
      ensemble  0.000734          0.000734          0.501291  0.541318   0.007428      0.000481            0.528551  -0.038438   683 34150  0.000228 0.001210 None
inner_selected  0.000618          0.000618          0.422012  0.529575   0.007923      0.000161            0.509517  -0.038438   683 34150  0.000020 0.001079 None
 lgb_regressor  0.000618          0.000618          0.422012  0.529575   0.007923      0.000161            0.509517  -0.038438   683 34150  0.000020 0.001079 None
         ridge  0.000591          0.000591          0.403921  0.537365   0.007150      0.000374            0.528551  -0.036564   683 34150  0.000159 0.001149 None
   always_down  0.000496          0.000496          0.339093  0.554788   0.008601      0.000116            0.509517  -0.051099   683 34150 -0.000130 0.000991 None
     always_up -0.000496         -0.000496         -0.339093  0.445212   0.008601     -0.000116            0.490483  -0.045772   683 34150 -0.000991 0.000130 None

95% confidence intervals use moving blocks of 5 trading dates. Paired excess CIs compare always-down on identical dates. Historical publication times and adjusted-price vintages are absent; delays are assumptions, not proof of historical availability. Earlier work inspected these periods, so this report cannot establish independent future superiority. A positive average alone does not prove a stable edge. External data is disabled.
