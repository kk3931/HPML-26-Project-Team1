# model_dir="Qwen/Qwen3-4B"
model_arr=('Qwen/Qwen3-0.6B')
model_dir=${model_arr[0]}
attention_implementation="flash_attention_2"
# attention_implementation="sdpa"
# max_tokens=32768
max_tokens=1024
num_gpus=1
limit=50

tasks="math"

token_budget="1024"

mode='attn'
output_dir="./${tasks}/$(basename "$model_dir")/${mode}"

python parallel_run_hf.py \
      --model_dir "$model_dir" \
      --tasks "$tasks" \
      --output_dir "$output_dir" \
      --attention_implementation "$attention_implementation" \
      --sparsity_method "eviction" \
      --num_gpus "$num_gpus" \
      --limit "$limit" \
      --max_tokens "$max_tokens" \
      --residual_length 64 \
      --eviction_mode "$mode" \
      --token_budget "$token_budget" \
      --smooth \
