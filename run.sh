# NANOCHAT_SEED=44 bash run_quartet_speed.sh 2>&1 | tee logs/runspeed_quartet_seed44.log
# NANOCHAT_SEED=44 bash run1000.sh 2>&1 | tee logs/run1000_baseline_seed44.log
NANOCHAT_SEED=43 bash run_quartet.sh 2>&1 | tee logs/run1000_quartet_seed43.log
cd ../fake_gpu
bash start_nohup.sh
