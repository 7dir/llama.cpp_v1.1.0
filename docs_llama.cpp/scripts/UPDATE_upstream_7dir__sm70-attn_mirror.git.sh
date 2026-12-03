
# script doc
# update fomr upstream github.com/7dir/sm70-attn_mirror.git

cd /home/user/src/00_LLM/A_prod/DEV_llama/7dir__sm70-attn_mirror.git
# 1. Забираем свежие ветки и все теги из оригинала
git fetch upstream --tags

# 2. Обновляем основную ветку (аналог кнопки Sync fork)
git checkout main
git merge upstream/main
git push origin --all

# 3. Превращаем нужный тег в полноценную ветку и отправляем к себе
#git push origin refs/tags/v1.2.0:refs/heads/v1.2.0
