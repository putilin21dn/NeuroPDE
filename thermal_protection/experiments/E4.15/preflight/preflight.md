# E4.15 preflight

Статус: `pass`.

Локальная полоса E4.13 общая для всех seed и порождена `sample_local_band` с generator seed 0. E4.15 вызывает ту же функцию с тем же seed и тем же порядком `torch.rand`. Меняется только `t_stop`: 1e-3 на 5e-3. Пространственные единичные числа и их аффинный образ совпадают побитово.

Seed 0 в E4.13 импортирован из более раннего прогона. E4.15 обучает его заново от E4.10 B. Это парное сравнение по seed и по точкам, но не побитовое повторение старой стохастической траектории.

## Нормализация

L = L_base + lambda_local * (mean(R1^2) + mean(R2^2))
λ заморожен и не пересчитывается. На стартовой сети E4.10 B локальный MSE одинаков для всех seed, потому что локальные точки общие: 342.972 на полосе E4.13 и 71.593 на полосе E4.15. Взвешенный член λ L_local равен 7.054e-6 и 1.472e-6. Доля этого члена в полной потере на старте падает примерно с 0.11 до 0.025 у seed 0, потому что среднее квадратов невязки на более поздних точках меньше. λ и деление на число точек не менялись. Подстраивать λ, чтобы сохранить стартовую долю, было бы вторым фактором, поэтому λ оставлен равным E4.13.

## Локальная выборка

| | E4.13 | E4.15 |
|---|---:|---:|
| точек в слое | 1024 | 1024 |
| t1 min | 0.000100389 | 0.000102116 |
| t1 max | 0.000999197 | 0.00499563 |
| x1 min | 0.495 | 0.495 |
| x1 max | 0.499999 | 0.499999 |
| средний шаг t1 | 8.78601e-07 | 4.78349e-06 |
| средний шаг x1 | 4.88639e-06 | 4.88639e-06 |
| средний NN t1 | 4.39054e-07 | 2.39041e-06 |
| средний NN x1 | 2.41477e-06 | 2.41477e-06 |

Checksum x1 E4.13: `7d3673a1f38d1cc226ad8289a91e069b15b9b53d4ba7495c4ea5a19f734ff77c`.
Checksum x1 E4.15: `7d3673a1f38d1cc226ad8289a91e069b15b9b53d4ba7495c4ea5a19f734ff77c`.
Checksum t1 E4.13: `df41cd0750593e116e2dff1034a6b2996e76f8ed41e63a0b58d97abc6eb9b4c0`.
Checksum t1 E4.15: `597e293f79e385a012d58cbcf5e7642eedc82ac2f9809c9297300b61d8386f31`.

Гистограмма t слоя 1, E4.13: [0,1e-4)=0, [1e-4,1e-3)=1024, [1e-3,5e-3)=0, [5e-3,1e-2)=0, [1e-2,0.1]=0.
Гистограмма t слоя 1, E4.15: [0,1e-4)=0, [1e-4,1e-3)=184, [1e-3,5e-3)=840, [5e-3,1e-2)=0, [1e-2,0.1]=0.

## Проверки

- cuda_available: да (критическая). CUDA нужна для того же протокола, что в E4.13
- tf32_disabled: да (критическая). matmul и cudnn TF32 выключены
- e410_checkpoint: да (критическая). C:\Users\dmitry\Documents\project\NeuroPDE\thermal_protection\outputs\exp4_10_local_physics_loss\target\checkpoint.pt
- e413_control_checkpoint: да (критическая). C:\Users\dmitry\Documents\project\NeuroPDE\thermal_protection\outputs\exp4_13_extended_robustness\control\checkpoint.pt
- e410_has_no_optimizer_state: да (критическая). пути оптимизатора: []
- init_fingerprint_is_e410b: да (критическая). 0528f0197c22a3667dcd6265405c33f0edb1996e9a833668dcf5338abb5b32b0:2a84772763ed4147bf2068ebd173c9b61942a5824fd2e69ec6412eec3e735f39
- init_path_is_not_e413: да (критическая). C:\Users\dmitry\Documents\project\NeuroPDE\thermal_protection\outputs\exp4_10_local_physics_loss\target\checkpoint.pt
- e413_A_seed_0: да (критическая). C:\Users\dmitry\Documents\project\NeuroPDE\thermal_protection\outputs\exp4_13_extended_robustness\temperature\seed_0\checkpoint.pt
- e413_A_seed_0_fingerprint: да (критическая). 608bd0a0b47b82d60c832615a5d418a53a8220d7f692cfb1bf757e3f624191d5:67b003abb7d95b4e45d3023c1bf18be2751e0356a7bda49f784cc69f9ab862c0
- e413_A_seed_0_is_not_init: да (критическая). E4.13 A не совпадает со стартом E4.10 B
- e413_A_seed_0_started_from_e410: да (критическая). 0528f0197c22a3667dcd6265405c33f0edb1996e9a833668dcf5338abb5b32b0:2a84772763ed4147bf2068ebd173c9b61942a5824fd2e69ec6412eec3e735f39
- e413_A_seed_5: да (критическая). C:\Users\dmitry\Documents\project\NeuroPDE\thermal_protection\outputs\exp4_13_extended_robustness\temperature\seed_5\checkpoint.pt
- e413_A_seed_5_fingerprint: да (критическая). d35c8b651de0d4bcbb3e5575eb6a762f2eb3a47718129ccb0203a9472368a6c3:fd3d92fc2b7027f7e4ced7f47e653febb2b08da700c84a0d57c3e6ea0ba54725
- e413_A_seed_5_is_not_init: да (критическая). E4.13 A не совпадает со стартом E4.10 B
- e413_A_seed_5_started_from_e410: да (критическая). 0528f0197c22a3667dcd6265405c33f0edb1996e9a833668dcf5338abb5b32b0:2a84772763ed4147bf2068ebd173c9b61942a5824fd2e69ec6412eec3e735f39
- e413_A_seed_7: да (критическая). C:\Users\dmitry\Documents\project\NeuroPDE\thermal_protection\outputs\exp4_13_extended_robustness\temperature\seed_7\checkpoint.pt
- e413_A_seed_7_fingerprint: да (критическая). c088833d361f7fab6e8c937f9ba9a05e76ced092901fe9b85681dffe04e7e9bb:85ce1362de71f9fa760903237bb356ac08888a6018f7bf213d42ea6047ad2278
- e413_A_seed_7_is_not_init: да (критическая). E4.13 A не совпадает со стартом E4.10 B
- e413_A_seed_7_started_from_e410: да (критическая). 0528f0197c22a3667dcd6265405c33f0edb1996e9a833668dcf5338abb5b32b0:2a84772763ed4147bf2068ebd173c9b61942a5824fd2e69ec6412eec3e735f39
- base_points_seed_0: да (критическая). C:\Users\dmitry\Documents\project\NeuroPDE\thermal_protection\outputs\exp4_12_interface_robustness\points\seed_0\collocation.pt
- base_hash_matches_e413_seed_0: да (критическая). a85dfb4435d4a1847c1682265fadef566fc2f3018d62a327df506b09e1a64e96
- base_hash_matches_metrics_seed_0: да (критическая). 6dde0ddf9b62cc50b95d3df215c4b4c997ab3222498f79efb9ffd7bf78fa163b
- base_points_seed_5: да (критическая). C:\Users\dmitry\Documents\project\NeuroPDE\thermal_protection\outputs\exp4_13_extended_robustness\points\seed_5\collocation.pt
- base_hash_matches_e413_seed_5: да (критическая). e41ed702ba6544912f92b072332330551079ed6abf95a78ed67311c3e0054582
- base_hash_matches_metrics_seed_5: да (критическая). c92bd21ab5344c33f30b93ff0a0cdc2fcc9774f8547959b6c3a1e301588a79c6
- base_points_seed_7: да (критическая). C:\Users\dmitry\Documents\project\NeuroPDE\thermal_protection\outputs\exp4_13_extended_robustness\points\seed_7\collocation.pt
- base_hash_matches_e413_seed_7: да (критическая). 85d8a5a9b1c6ccd3fdcdddc854841d3415ef2b1a016dad92beda126b83418a9d
- base_hash_matches_metrics_seed_7: да (критическая). ffd929ab8f83d3cbc5e19823a6fd768bc7797317585f21d0678513ad6f911d56
- base_samples_differ_across_seeds: да (критическая). внутренние точки seed 0, 5 и 7 попарно различаются
- base_linspace_shared: да (критическая). граничные linspace совпали между seed
- stored_local_files_match: да (критическая). E4.10 и копия E4.13 локальной полосы совпали
- regenerated_local_matches_e413: да (критическая). повтор sample_local_band(TARGET_BAND, seed=0) совпал с файлом
- local_x_hash_matches_config: да (критическая). 7d3673a1f38d1cc226ad8289a91e069b15b9b53d4ba7495c4ea5a19f734ff77c
- generator_replay_exact: да (критическая). те же четыре блока torch.rand, аффинное отображение только меняет границы t
- local_x_unchanged: да (критическая). x обоих слоёв совпали побитово
- local_t_changed: да (критическая). t обоих слоёв изменились
- local_count_unchanged: да (критическая). {'layer_1': 1024, 'layer_2': 1024}
- local_time_window: да (критическая). новая полоса полуинтервал [1e-4, 5e-3) и большая часть точек лежит после 1e-3
- local_space_window: да (критическая). пространственная полоса |x-0.5| < 0.005, стык не входит
- only_t_stop_changed: да (критическая). t_stop 1e-3 -> 5e-3
- local_loss_is_mean: да (критическая). L = L_base + lambda_local * (mean(R1^2) + mean(R2^2))
- protocol_A_coefficients: да (критическая). λ_T, λ_q=0, λ_local, Adam, LBFGS, clip совпали с E4.13 A
- interface_hash: да (критическая). 68b3fed1aa536331f56da02016259c4b72a87e3c94fd0dc9f31ca31c2eeea140
- set_seed_does_not_change_weights_0: да (критическая). веса остаются E4.10 B
- lambda_multiplies_mean_seed_0: да (критическая). local=71.59318542480469
- set_seed_does_not_change_weights_5: да (критическая). веса остаются E4.10 B
- lambda_multiplies_mean_seed_5: да (критическая). local=71.59318542480469
- set_seed_does_not_change_weights_7: да (критическая). веса остаются E4.10 B
- lambda_multiplies_mean_seed_7: да (критическая). local=71.59318542480469
- architecture_unchanged: да (критическая). MultichannelLayer, tanh, 12801 параметров на слой
- pde_coefficients: да (критическая). k1=1, k2=5, rho=c=1, xi=0.5, t_final=0.1
- evaluation_grids: да (критическая). те же _axes и interface_refined_axes, что у E4.13
- fd_reference: да (критическая). C:\Users\dmitry\Documents\project\NeuroPDE\thermal_protection\outputs\exp4_two_layer_transient\fd_reference.npz совпал с сеткой 800×4001, зазор по координатам не больше 1e-12
- core_sources_not_modified: да (критическая). git чист либо недоступен, хеши файлов записаны
- per_seed_init_independent: да (критическая). каждый seed заново читает checkpoint E4.10 B; веса предыдущего seed не переносятся
- shared_local_sample_is_intentional: да (пояснение). Локальная полоса E4.13 одна на все seed, generator seed 0. E4.15 сохраняет эту общность и меняет только t_stop. Отдельная локальная выборка на training seed была бы вторым фактором.

Критических отказов нет. Обучение разрешено.
