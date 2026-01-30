本项目需要安装opencv-python库和matplotlib库：

```
pip install opencv-python==4.5.1.48
pip install matplotlib
```

pysift.py为SIFT方法的python版本实现脚本，template_matching_demo.py完成利用SIFT方法实现特征点提取与匹配的任务。

![SIFT结果](D:\研究生课程PPT\CV\SIFT结果.png)

right2left.py为将右侧视图转化到左侧视图的脚本。

由于cv2.warpPerspective函数存在左侧视图对右侧视图转化过程中，偏左的像素转换坐标系后坐标为负数而导致信息缺失的问题，因此在left2right.py文件中对右侧视图的左边进行填充后再计算H矩阵，达成对齐效果。

![image-20241201024115114](C:\Users\20448\AppData\Roaming\Typora\typora-user-images\image-20241201024115114.png)

MutiHomography.py实现多单应矩阵的图像拼接。



