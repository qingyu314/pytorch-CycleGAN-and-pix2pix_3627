`pytorch-CycleGAN-and-pix2pix`文件夹下代码内容：

1. `models/networks.py:461`加入了物理退化模型（乘性），模拟散斑噪声的生成方式，并在`models/networks.py:158`处注册模型
2. `models/cycle_gan_model.py:80`注释处为使用物理退化模型（非对称模型）的方法，使用的时候上一条语句得注释掉
3. `data/ultrasound_dataset.py`和`data/ultrasound2_dataset.py`为用于超声的dataset，区别在于前者图片是512\*512的，后者是256\*256的

`NR_IQA_1`为质量评估模块（`NR_IQA`文件夹是废案）

1. `core_evaluator.py`为核心评估代码
2. `data_factory.py`是预处理图像（单通道、归一化）
3. `model_factory.py`利用cyclegan原生代码的networks模块加载模型（符合工厂模式）
4. `option_iqa.py`为传入参数
5. `scan_stat.py`我记得是限定一个值，自动寻找低于此分数的【最高分图】并返回绝对路径
6. `visualize_mask.py`给某一张图片画buttom-K的图片的掩码（可以理解为把伪影部分涂上掩码）

`scripts`中新加了一些脚本

1. `my_test_script.sh`和`my_train_script.sh`顾名思义是我用于测试的脚本，还有其它参数见`options`文件夹
2. `test_cyclegan_single.sh`和`test_cyclegan_single2.sh`是用于单臂测试/输出的，即$A \rightarrow B$或者$B \to A$。下面的`test_single.sh`是官方的pix2pix测试样例，不是cyclegan的

`datasets`数据集说明

1. `horse2zebra`是官方提供的数据集
2. `koniq`是我从koniq10k提取出来的数据集，取了$\ge75$的图片作为高质量图，后续加以散斑噪声，
3. `multi_data`是加了**一个**伪影，`muilti_data2`是加了**三个**伪影

测试集位置：`../preprocess_cyclegan/multi_usdata_test`

构建方法说明：

1. `../preprocess_cyclegan/multi_class_us_img_crop`为高质量图的文件夹，图片已经取出核心部分并分割成正方形；`../preprocess_cyclegan/multi_artifact`为低质量图的文件夹，经过`../preprocess_cyclegan/generate_artifact_part.py`脚本，构建三个较大伪影块
2. `multi_hq`和`multi_lq`文件夹分别是来自前两个文件夹，但是除去训练集的部分
3. `multi_midq`是直接通过高质量图的文件夹，构建稍微小一点的一个伪影块，也是用`../preprocess_cyclegan/generate_artifact_part.py`
4. 可以用`../preprocess_cyclegan/generate_artifact_part.py`这个脚本定制伪影，可以改--num --rmin --rmax这三个，以及speckle（散斑）严重程度，其他的可以不改