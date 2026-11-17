# Conservative walk-forward research

All 3 outer folds and 50 target stocks are included. Models train on Top100, using only labels passing availability cutoff. Hyperparameters use an earlier 60-day inner split. Daily/cumulative scores follow the official linear return objective. The inner_selected policy chooses the deployable recipe using only inner data. Outer leaderboard winners are descriptive.

         model     score  mean_daily_score  cumulative_score  accuracy  daily_std  daily_median  positive_day_ratio  worst_day  days  rows    ci_low  ci_high  auc
         ridge  0.000777          0.000777          0.530381  0.537247   0.007566      0.000194            0.521230  -0.037742   683 34150  0.000213 0.001222 None
      ensemble  0.000739          0.000739          0.504778  0.540176   0.007724      0.000443            0.521230  -0.037742   683 34150  0.000193 0.001200 None
       elastic  0.000715          0.000715          0.488049  0.544422   0.007784      0.000313            0.516837  -0.037742   683 34150  0.000118 0.001229 None
   always_down  0.000496          0.000496          0.339093  0.554788   0.008601      0.000116            0.509517  -0.051099   683 34150 -0.000130 0.000991 None
 lgb_regressor  0.000472          0.000472          0.322385  0.527701   0.008001     -0.000166            0.490483  -0.038438   683 34150 -0.000149 0.000939 None
inner_selected  0.000457          0.000457          0.312019  0.517540   0.008076      0.000093            0.502196  -0.037742   683 34150 -0.000136 0.000961 None
     always_up -0.000496         -0.000496         -0.339093  0.445212   0.008601     -0.000116            0.490483  -0.045772   683 34150 -0.000991 0.000130 None

95% confidence intervals use moving blocks of 5 trading dates. Paired excess CIs compare always-down on identical dates. Historical publication times and adjusted-price vintages are absent; delays are assumptions, not proof of historical availability. Earlier work inspected these periods, so this report cannot establish independent future superiority. A positive average alone does not prove a stable edge. External data is disabled.
