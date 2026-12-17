# RTX 3060 Laptop calibration
Use Python 3.10 or later with NumPy and pandas. Run the following in this directory. All outputs are included. The original PGS_3060*.zip is the measurement source. measure_inference.py is the original collection tool and does not need to be rerun.

    python analyze.py > analysis.txt


predictions.csv contains the 40 structured Llama single-client observations. Timings are mean decode ms per generated token per request, excluding prefill and client overhead. m approximates mean KV tokens based on reported counts. The nominal intercept uses the paper's weight size and assumed bandwidth, not measured memory traffic. Four folds hold out entire input lengths, ten rows at a time. The fixed slope estimate fits only the mean residual on the other three lengths. The linear comparison fits both coefficients. The five repeated reference-prompt measurements are separate from training. The concurrent groups are client-level measurements only. Hardware data are endpoint samples. The analysis does not estimate sustained power, thermal throttling or per-iteration interference.

The sensitivity.csv in ../dynamic/measured uses the dynamic-admission simulator and the rounded full-data fitted offset 2.96537 ms as a hypothetical shared setting for S1–S4. All three methods use identical arrival seeds. Summary percentages compare the mean across ten runs against the smaller of the SAS and JSQ-speed means. This is not validation of the three desktop GPU types. The measurement archive includes device and software metadata.
