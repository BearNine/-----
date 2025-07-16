# docker使用技巧
首先docker是运行在linux系统中的，如果想在windows中使用docker，需要wsl2（windows system of linux）这一个工具。有了wsl，就可以在windows中下载docker desktop愉快的使用docker了

# docker的本质
docker本质是创建一个小型的linux环境（容器），让特定的程序在容器中运行，从而节省掉环境配置，数据加载这一操作。docker有镜像，容器，dockerfile三种。镜像可以类比模具，容器类比糕点。有了镜像可以创建容器，向容器中挂载自己的资源，从而实现在容器的环境中中操纵自己的资源。而dockerfile则是制造镜像的文件，相当于模具的图纸，从而创建出有特定环境的镜像。

# 我目前是如何使用docker的
目前我把docker当作conda环境使用，因为vscode对conda环境很不友好，经常出现读不到conda环境的包。我从dockerhub上拉取docker的python版本镜像，run一个容器，向容器中pip所需要的包，再将其封装成一个镜像。

# docker代码
首先在cmd中输入wsl进入linux系统。
- docker images：查看目前的镜像
- docker ps (-a)：查看正在运行的（所有）容器
- docker run --gpus all -p 80:80 -v /所需挂载到容器的宿主机目录:/workspace -it --name=想要的名字 镜像名字(或id) /bin/bash：利用镜像创建一个容器，gpus全部挂载进去，端口映射80到80，所需要在容器内操作外部文件的外部目录映射到容器中的目录
- docker start 容器名
- docker stop 容器名
- docker exec -it 容器名 /bin/bash：exec指进去正在运行的容器，-i表示你能和它交互，-t产生一个终端能显示出来交互，后面的/bin/bash指的是终端中运行bash（linux的cmd）
- docker commit [OPTIONS] [容器id] [想要的镜像名字:[版本号]]：使用现有的容器id创建新的镜像，options中-a：指定作者，-m：生成说明信息

# docker遇到的问题
- (HTTP code 500) server error - error while creating mount source path：在docker desktop中![alt text](image.png)restart一下。