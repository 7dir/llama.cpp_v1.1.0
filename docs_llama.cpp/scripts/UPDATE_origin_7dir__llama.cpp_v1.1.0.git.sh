
# script doc
# update fomr upstream https://github.com/ggml-org/llama.cpp
# git remote add upstream https://github.com/ggml-org/llama.cpp

cd /home/user/src/00_LLM/A_prod/DEV_llama/7dir__llama.cpp_v1.1.0.git

# 1. Забираем свежие ветки и все теги из оригинала
#git fetch upstream --tags

# 2. Обновляем основную ветку (аналог кнопки Sync fork)
#git checkout master
#git merge upstream/master
git pull origin master
git push origin --all

# 3. Превращаем нужный тег в полноценную ветку и отправляем к себе
#git push origin refs/tags/v1.2.0:refs/heads/v1.2.0


