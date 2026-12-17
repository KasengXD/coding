# Variable definitions for the segment risk table (final_segment_risk)

Source note: these definitions describe the columns written by scripts 06, 09, 10 and 11 of the project code (final_segment_risk.csv / .gpkg). They are project documentation, not thesis text. Every column is stored per pipeline segment.

## V.1 Identifiers and geometry
segment_id is the unique identifier of a pipeline segment, written as SEG followed by four digits (for example SEG0001). The pipeline centreline is cut into segments of about 500 m, and every result in the risk table is reported per segment. length_m is the segment length in metres.

## V.2 Pillar scores E_s, D_s, T_s, H_s and P_s
Each pillar score is scaled from 0 to 1, where 1 means higher risk. E_s is the environmental and right-of-way (ROW) exposure score, built from satellite indicators such as encroachment density, vegetation loss and land cover inside the ROW buffers. D_s is the UAV asset defect condition score, built from SegFormer measurements of corrosion area, crack length and coating loss. T_s is the terrain instability score, built from DEM slope and relief. H_s is the hydrological and flood hazard score, built from distance to rivers, river crossings, surface-water occurrence and flood-zone overlap. P_s is the optional predictive pillar built from the failure probabilities pf_xgboost and pf_weibull. A pillar score is missing (not zero) when its evidence does not exist for the segment.

## V.3 Composite risk index R_s and risk tier
R_s is the composite segment risk index from 0 to 1, calculated by Weighted Linear Combination (WLC): R_s = w_e E_s + w_d D_s + w_t T_s + w_h H_s, where the weights come from the Analytic Hierarchy Process (AHP) and the Consistency Ratio must be below 0.10. risk_tier classifies R_s into Low (below 0.25), Moderate (0.25 to below 0.50), High (0.50 to below 0.75) and Critical (0.75 or above). rank_R_s is the rank of the segment by R_s, where 1 is the highest risk. R_s_pf, risk_tier_pf and rank_R_s_pf are the same quantities for the optional predictive-enhanced variant that adds the pillar P_s.

## V.4 UAV coverage and evidence completeness
uav_inspected is True when at least one UAV tile exists for the segment and False otherwise. When uav_inspected is False the UAV defect pillar D_s is missing, the defect columns are empty, and the segment is not inspected: it must never be read as low risk or defect-free. n_uav_tiles is the number of UAV tiles. evidence_weight is the share of the total AHP weight that was actually observed for the segment, from 0 to 1, where 1 means all pillars were available. n_pillars_used is the number of pillars used for the score. missing_handling says how missing pillars were treated: renorm re-normalises the weights over the available pillars, prior replaces the missing pillar with the mean of segments that have it.

## V.5 Satellite coverage
obs_valid_frac is the share of the 100 m ROW buffer that was observed at both satellite dates, from 0 to 1. low_coverage is True when obs_valid_frac is below 0.5 (cloud or missing data). For low-coverage segments the satellite-derived indicators are unknown, not zero, so E_s is missing.

## V.6 Failure probability columns
pf_xgboost, pf_random_forest, pf_lightgbm and pf_logistic are the mean out-of-fold failure probabilities of the tabular models for the assets of a segment. pf_weibull is the age-based Weibull failure probability P_f = 1 - R(t), where R(t) = exp(-(t / eta)^beta). pf_weibull_5yr is the conditional probability of failure within the next 5 years given survival to the current age.

## V.7 UAV physical defect measurements
corrosion_area_cm2 is the corrosion area in square centimetres, calculated as the number of corrosion pixels times the squared ground sampling distance (GSD) in metres times 10000. coating_loss_area_cm2 is the coating-loss area in square centimetres, calculated in the same way. crack_length_m is the crack length in metres measured along the skeleton centreline of the crack mask. defect_density is the defect area divided by the inspected pipe surface area. These columns are empty for segments with uav_inspected False.

## V.8 Context indicators from the macro-corridor and meso-site tiers
enc_density_100 is the share of the 100 m ROW buffer affected by encroachment, A(E_i) / A(B_i). vegloss_density_100 is the share of the buffer where natural vegetation was lost. slope_mean_deg is the mean terrain slope in degrees. relief_m is the elevation range within the buffer in metres. dist_water_m is the distance from the segment to the nearest river or stream in metres. water_crossings is the number of waterways crossing the segment. water_occ_mean is the mean surface-water occurrence percentage.

## V.9 Synthetic-data flag
simulated is True for every row produced from the synthetic demonstration data (work_demo folder, SIMULATED.flag file). Simulated rows test the software and are not thesis results; any answer based on them must be marked [Simulated].
