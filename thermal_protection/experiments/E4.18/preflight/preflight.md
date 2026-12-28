# E4.18. Preflight

Статус: `pass`.

Проверены сохранённые checkpoint, history, конфигурации, базовые и локальные точки, сетка 800×4001 и правило лучшего checkpoint. Модели на этом шаге загружались на CPU и не сохранялись.

Имя `final_fingerprint` в train.json — отпечаток лучшего состояния, которое лежит в `checkpoint.pt` под ключами `model_layer_1` и `model_layer_2`. Последний шаг хранится отдельно в `last_checkpoint.pt` и в оценке не используется.

| Проверка | Статус | Деталь |
|---|---|---|
| lambda_increased | pass | 2.0567476913410404e-08 -> 1.4407006613337981e-07, отношение 7.004752 |
| only_lambda_local_in_config | pass | конфигурации совпали вне λ_local |
| e410_checkpoint_exists | pass | C:\Users\dmitry\Documents\project\NeuroPDE\thermal_protection\outputs\exp4_10_local_physics_loss\target\checkpoint.pt |
| e410_has_no_optimizer | pass | в E4.10 B нет ключей оптимизатора |
| e410_fingerprint | pass | 0528f0197c22a3667dcd6265405c33f0edb1996e9a833668dcf5338abb5b32b0:2a84772763ed4147bf2068ebd173c9b61942a5824fd2e69ec6412eec3e735f39 |
| local_points_file | pass | C:\Users\dmitry\Documents\project\NeuroPDE\thermal_protection\experiments\E4.15\data\local_points_extended.pt |
| local_hashes_match_e415_summary | pass | checksum x/t локальной полосы |
| evaluation_grid_function_shared | pass | E4.15 и E4.17 вызывают один _axes и один список сеток |
| fd_reference_exists | pass | C:\Users\dmitry\Documents\project\NeuroPDE\thermal_protection\outputs\exp4_two_layer_transient\fd_reference.npz |
| fd_grid_matches_800x4001 | pass | x True, t True, shape (4001, 800) |
| E4.15_seed_0_files | pass | checkpoint True, history True |
| E4.15_seed_0_no_optimizer | pass | checkpoint без состояния оптимизатора |
| E4.15_seed_0_fingerprint | pass | 2899a26eaecfb9e658e2d53b9eac1ec0e7ff8c6d87e1354f2cab866bae03ea5a:b0c35c5033c542e504d28a502fddce3fcf452f749d44daad7953ad8f7aa3bdde |
| E4.15_seed_0_start | pass | 0528f0197c22a3667dcd6265405c33f0edb1996e9a833668dcf5338abb5b32b0:2a84772763ed4147bf2068ebd173c9b61942a5824fd2e69ec6412eec3e735f39 |
| E4.15_seed_0_architecture | pass | тензоров состояния 44 |
| E4.15_seed_0_history_keys | pass | все нужные ряды есть |
| E4.15_seed_0_best_rule | pass | история 1501 lbfgs, train.json 1501 lbfgs |
| E4.15_seed_0_base_points | pass | checksum базовых точек совпал с samples.json E4.13 |
| E4.15_seed_0_local_points | pass | копия полосы совпала с data/local_points_extended.pt |
| E4.15_seed_0_base_recomputed | pass | повторный hash исходного collocation.pt |
| E4.17_seed_0_files | pass | checkpoint True, history True |
| E4.17_seed_0_no_optimizer | pass | checkpoint без состояния оптимизатора |
| E4.17_seed_0_fingerprint | pass | 0057e33a54a8271f8794caf078fec43d4a75afbe2866e6bf14b73cc374ef0e68:4719c37f8993ad08a0025e212f475b78f30eaacb2a65f0fda1fb5f4a94bbff5d |
| E4.17_seed_0_start | pass | 0528f0197c22a3667dcd6265405c33f0edb1996e9a833668dcf5338abb5b32b0:2a84772763ed4147bf2068ebd173c9b61942a5824fd2e69ec6412eec3e735f39 |
| E4.17_seed_0_architecture | pass | тензоров состояния 44 |
| E4.17_seed_0_history_keys | pass | все нужные ряды есть |
| E4.17_seed_0_best_rule | pass | история 1509 lbfgs, train.json 1509 lbfgs |
| E4.17_seed_0_base_points | pass | checksum базовых точек совпал с samples.json E4.13 |
| E4.17_seed_0_local_points | pass | копия полосы совпала с E4.15 |
| E4.17_seed_0_base_recomputed | pass | повторный hash исходного collocation.pt |
| seed_0_base_points_shared | pass | внутренние и граничные checksum совпали |
| seed_0_checksum_metadata | pass | E4.17 не записал в train.json ключи interface_t, interface_x, local_t, local_x; файлы полосы и исходный collocation.pt при этом совпали |
| seed_0_same_start | pass | старт E4.10 B |
| E4.15_seed_5_files | pass | checkpoint True, history True |
| E4.15_seed_5_no_optimizer | pass | checkpoint без состояния оптимизатора |
| E4.15_seed_5_fingerprint | pass | 6a88f0b8ab0b2cc9953b1aec21e64d0b8a25ca7af6ae3eee02347dfbf7a96f2b:d8352cf1c503f574865ef2582709ecee3ceaee847cd95be80b2f66fcb3e92019 |
| E4.15_seed_5_start | pass | 0528f0197c22a3667dcd6265405c33f0edb1996e9a833668dcf5338abb5b32b0:2a84772763ed4147bf2068ebd173c9b61942a5824fd2e69ec6412eec3e735f39 |
| E4.15_seed_5_architecture | pass | тензоров состояния 44 |
| E4.15_seed_5_history_keys | pass | все нужные ряды есть |
| E4.15_seed_5_best_rule | pass | история 1500 lbfgs, train.json 1500 lbfgs |
| E4.15_seed_5_base_points | pass | checksum базовых точек совпал с samples.json E4.13 |
| E4.15_seed_5_local_points | pass | копия полосы совпала с data/local_points_extended.pt |
| E4.15_seed_5_base_recomputed | pass | повторный hash исходного collocation.pt |
| E4.17_seed_5_files | pass | checkpoint True, history True |
| E4.17_seed_5_no_optimizer | pass | checkpoint без состояния оптимизатора |
| E4.17_seed_5_fingerprint | pass | e5bdf24d966b4772ec291cc65759894c57e1430bbee2ea7b82ae2705f36b2185:50478c6bdf26d2ba5cfc395073eaf910b02792e3b278243194b40e956ddf48f7 |
| E4.17_seed_5_start | pass | 0528f0197c22a3667dcd6265405c33f0edb1996e9a833668dcf5338abb5b32b0:2a84772763ed4147bf2068ebd173c9b61942a5824fd2e69ec6412eec3e735f39 |
| E4.17_seed_5_architecture | pass | тензоров состояния 44 |
| E4.17_seed_5_history_keys | pass | все нужные ряды есть |
| E4.17_seed_5_best_rule | pass | история 1509 lbfgs, train.json 1509 lbfgs |
| E4.17_seed_5_base_points | pass | checksum базовых точек совпал с samples.json E4.13 |
| E4.17_seed_5_local_points | pass | копия полосы совпала с E4.15 |
| E4.17_seed_5_base_recomputed | pass | повторный hash исходного collocation.pt |
| seed_5_base_points_shared | pass | внутренние и граничные checksum совпали |
| seed_5_checksum_metadata | pass | E4.17 не записал в train.json ключи interface_t, interface_x, local_t, local_x; файлы полосы и исходный collocation.pt при этом совпали |
| seed_5_same_start | pass | старт E4.10 B |
| E4.15_seed_7_files | pass | checkpoint True, history True |
| E4.15_seed_7_no_optimizer | pass | checkpoint без состояния оптимизатора |
| E4.15_seed_7_fingerprint | pass | 456772cb52ee31c4ffbf8dbd0f89728311b01a6efde735583cb7a0544d7b709f:4890d2966150e76898ebebc5d60e6d1b438a648d82531747319449d8d5f8a0f8 |
| E4.15_seed_7_start | pass | 0528f0197c22a3667dcd6265405c33f0edb1996e9a833668dcf5338abb5b32b0:2a84772763ed4147bf2068ebd173c9b61942a5824fd2e69ec6412eec3e735f39 |
| E4.15_seed_7_architecture | pass | тензоров состояния 44 |
| E4.15_seed_7_history_keys | pass | все нужные ряды есть |
| E4.15_seed_7_best_rule | pass | история 1509 lbfgs, train.json 1509 lbfgs |
| E4.15_seed_7_base_points | pass | checksum базовых точек совпал с samples.json E4.13 |
| E4.15_seed_7_local_points | pass | копия полосы совпала с data/local_points_extended.pt |
| E4.15_seed_7_base_recomputed | pass | повторный hash исходного collocation.pt |
| E4.17_seed_7_files | pass | checkpoint True, history True |
| E4.17_seed_7_no_optimizer | pass | checkpoint без состояния оптимизатора |
| E4.17_seed_7_fingerprint | pass | 6c6705b4ed58f79b28b596f0574426268fcd741b10f31446f76bf5da1fecee7f:215b593de5a20a00262a508a6469799aac2bfcb9c7ce9aaa9ef7cd4af0609ae1 |
| E4.17_seed_7_start | pass | 0528f0197c22a3667dcd6265405c33f0edb1996e9a833668dcf5338abb5b32b0:2a84772763ed4147bf2068ebd173c9b61942a5824fd2e69ec6412eec3e735f39 |
| E4.17_seed_7_architecture | pass | тензоров состояния 44 |
| E4.17_seed_7_history_keys | pass | все нужные ряды есть |
| E4.17_seed_7_best_rule | pass | история 1500 lbfgs, train.json 1500 lbfgs |
| E4.17_seed_7_base_points | pass | checksum базовых точек совпал с samples.json E4.13 |
| E4.17_seed_7_local_points | pass | копия полосы совпала с E4.15 |
| E4.17_seed_7_base_recomputed | pass | повторный hash исходного collocation.pt |
| seed_7_base_points_shared | pass | внутренние и граничные checksum совпали |
| seed_7_checksum_metadata | pass | E4.17 не записал в train.json ключи interface_t, interface_x, local_t, local_x; файлы полосы и исходный collocation.pt при этом совпали |
| seed_7_same_start | pass | старт E4.10 B |

Расхождений, которые требовали бы остановки, нет. Исторические файлы не изменялись.

## Дополнение после пересчёта

Повторная оценка на GPU не сдвинула параметры: максимальный зазор state dict после inference и после градиентного снимка равен нулю, sha256 каждого `checkpoint.pt` до и после совпал. Опубликованные strong-form, RMSE слоёв, целевая RMSE и headline relative L2 воспроизведены; наибольший абсолютный зазор среди 78 сравнений равен 7.4e-11.

Local MSE на загруженных весах совпал с `history[best_index]`. Полный total на отдельных шагах LBFGS не всегда равен сумме записанных компонент и повторному вычислению на checkpoint. У лучшей точки E4.15 seed 7 history total равен 1.01475e-4, а loss сохранённых весов — 9.919e-5. У E4.17 seed 0 и 5 расхождение того же порядка 1e-6. Это расхождение записи line search, а не другая модель: fingerprint лучшего состояния совпал, local MSE совпал. Выводы о local MSE опираются на значение, пересчитанное на весах.
