# Conservative walk-forward research

All 3 outer folds and 50 target stocks are included. Models train on Top100, using only labels passing availability cutoff. Hyperparameters use an earlier 60-day inner split. Daily/cumulative scores follow the official linear return objective. The inner_selected policy chooses the deployable recipe using only inner data. Outer leaderboard winners are descriptive.

         model     score  mean_daily_score  cumulative_score  accuracy  daily_std  daily_median  positive_day_ratio  worst_day  days  rows    ci_low  ci_high  auc
       elastic  0.000745          0.000745          0.508494  0.544246   0.007706      0.000215            0.515373  -0.037742   683 34150  0.000155 0.001243 None
      ensemble  0.000733          0.000733          0.500861  0.540791   0.007651      0.000628            0.537335  -0.038438   683 34150  0.000173 0.001180 None
         ridge  0.000628          0.000628          0.428753  0.535900   0.007588      0.000194            0.521230  -0.038438   683 34150  0.000072 0.001087 None
 lgb_regressor  0.000527          0.000527          0.360234  0.530630   0.008026     -0.000073            0.493411  -0.038438   683 34150 -0.000097 0.000993 None
   always_down  0.000496          0.000496          0.339093  0.554788   0.008601      0.000116            0.509517  -0.051099   683 34150 -0.000130 0.000991 None
inner_selected  0.000369          0.000369          0.251798  0.516984   0.007954      0.000102            0.503660  -0.036370   683 34150 -0.000210 0.000890 None
     always_up -0.000496         -0.000496         -0.339093  0.445212   0.008601     -0.000116            0.490483  -0.045772   683 34150 -0.000991 0.000130 None

95% confidence intervals use moving blocks of 5 trading dates. Paired excess CIs compare always-down on identical dates. Historical publication times and adjusted-price vintages are absent; delays are assumptions, not proof of historical availability. Earlier work inspected these periods, so this report cannot establish independent future superiority. A positive average alone does not prove a stable edge. External data is disabled.
