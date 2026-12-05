# model_arr=('Qwen/Qwen3-4B')
model_arr=('Qwen/Qwen3-0.6B')
model_dir=${model_arr[0]}
echo $model_dir
attention_implementation="flash_attention_2"
# attention_implementation="sdpa"
# max_tokens=32768
max_tokens=1024
num_gpus=1
limit=50

tasks="math"


output_dir="./${tasks}/$(basename "$model_dir")/dense"
python parallel_run_hf.py \
      --model_dir "$model_dir" \
      --tasks "$tasks" \
      --output_dir "$output_dir" \
      --attention_implementation "$attention_implementation" \
      --sparsity_method "dense" \
      --num_gpus "$num_gpus" \
      --limit "$limit" \
      --max_tokens "$max_tokens" \
