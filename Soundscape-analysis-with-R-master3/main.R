# 加载 AcouIndexAlpha 计算脚本
setwd("G:/Rproject_code/Soundscape-analysis-with-R-master2")
source("AcouIndexAlpha.r")

# 定义多个输入数据的根目录
root_dirs <- c(
      # 原始数据目录
  


  
  "F:\\"
  
  
  
  
  # 新增数据目录
)

output_roots <- c(
    # 原始 CSV 目录
  "F:\\"

  
)

# 遍历所有 root_dirs 处理 WAV 文件
for (k in seq_along(root_dirs)) {
  
  root_dir <- root_dirs[k]          # 当前数据集根目录
  output_root <- output_roots[k]    # 当前 CSV 结果保存目录
  
  # 获取所有四级子目录下的 WAV 文件
  wav_files <- list.files(root_dir, pattern = "\\.(wav|WAV)$", recursive = TRUE, full.names = TRUE)
  
  # 检查是否找到音频文件
  if (length(wav_files) == 0) {
    print(paste("警告: 没有找到 WAV 文件，检查 root_dir 是否正确:", root_dir))
    next  # 跳过当前数据集，继续下一个
  }
  
  # 遍历所有 WAV 文件
  for (wav_path in wav_files) {
    
    # 读取 WAV 文件
    wave <- readWave(wav_path)
    
    # 计算音频特征
    Result <- AcouIndexAlpha(wave, stereo=FALSE, min_freq = 0, max_freq = 16000, 
                             anthro_min = 0, anthro_max = 1000, bio_min=1000, bio_max=12000, 
                             wl=512, j=5, AcouOccupancy=FALSE, Bioac=TRUE, Hf=TRUE, 
                             Ht=TRUE, H=TRUE, ACI=TRUE, AEI_villa=TRUE, M=TRUE, 
                             NDSI=FALSE, ADI=TRUE, NP=FALSE)
    
    # 计算当前文件的相对路径（去掉 root_dir 部分）
    relative_path <- gsub(paste0("^", gsub("\\\\", "/", root_dir), "/"), "", gsub("\\\\", "/", wav_path))
    
    # 获取 WAV 文件所在的子目录（四级目录结构）
    subdir_relative <- dirname(relative_path)
    
    # 在 output_root 目录下重建原始的四级子目录结构
    output_subdir <- file.path(output_root, subdir_relative)
    if (!dir.exists(output_subdir)) {
      dir.create(output_subdir, recursive = TRUE)
    }
    
    # 设置 CSV 文件路径
    csv_path <- file.path(output_subdir, "Acoustic_Analysis_Results.csv")
    
    # 读取或初始化 CSV 结果表
    if (file.exists(csv_path)) {
      TableTotal <- read.csv(csv_path, row.names = 1)
    } else {
      TableTotal <- data.frame()
    }
    
    # 追加新计算的结果
    TableTotal <- rbind(TableTotal, Result$Mono_left)
    rownames(TableTotal)[nrow(TableTotal)] <- basename(wav_path)  # 以文件名作为行名
    
    # 保存 CSV 文件
    write.csv(TableTotal, file = csv_path, row.names = TRUE)
    
    print(paste("Results saved to:", csv_path))
  }
}
############################################
# 计算 Acoustic Richness Index (AR)
############################################

for (output_root in output_roots) {
  
  csv_files <- list.files(output_root, pattern = "Acoustic_Analysis_Results.csv",
                          recursive = TRUE, full.names = TRUE)
  
  for (csv_path in csv_files) {
    
    df <- read.csv(csv_path, row.names = 1)
    
    # 检查是否包含 M 和 Ht
    if(!("M_left" %in% colnames(df)) || !("Ht_left" %in% colnames(df))){
      next
    }
    
    M  <- df$M_left
    Ht <- df$Ht_left
    
    rank_M  <- rank(M)
    rank_Ht <- rank(Ht)
    
    n <- length(M)
    
    AR <- (rank_M * rank_Ht) / (n^2)
    
    # 加入 AR 列
    df$AR <- AR
    
    write.csv(df, csv_path)
    
    print(paste("AR added to:", csv_path))
  }
}









#setwd("G:/Rproject_code/Soundscape-analysis-with-R-master")
#source("AcouIndexAlpha.r")

#setwd("D:\\1月\\WS2\\20240126")
#WaveNames<-dir()
#TableTotal<-NULL
#for (i in 1: length(WaveNames))
#  
#{
  
#  wave<-readWave(WaveNames[i])
  
#  Result<-AcouIndexAlpha(wave, stereo=FALSE, min_freq = 0, max_freq = 16000, 
#                        anthro_min = 0, anthro_max = 1000, bio_min=1000, bio_max=12000, 
#                        wl=512, j=5, AcouOccupancy=FALSE, Bioac=TRUE, Hf=FALSE, 
#                        Ht=TRUE, H=FALSE, ACI=TRUE, AEI_villa=TRUE, M=FALSE, 
#                        NDSI=FALSE, ADI=TRUE, NP=FALSE)
  
  
# TableTotal<-rbind(TableTotal,Result$Mono_left)
# 
#}
#rownames(TableTotal)<-WaveNames

#TableTotal

