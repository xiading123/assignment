import numpy as np
import cv2
import pysift
from matplotlib import pyplot as plt
import time
import logging
logger = logging.getLogger(__name__)

MIN_MATCH_COUNT = 10

#加载并显示图像
img1 = cv2.imread('./img/template/box.png', 0)           # queryImage
img2 = cv2.imread('./img/template/box_in_scene.png', 0)  # trainImage


# 计算SIFT关键点和描述符，并显示计算时间和画出特征点
start = time.time()
kp1, des1 = pysift.computeKeypointsAndDescriptors(img1)
kp2, des2 = pysift.computeKeypointsAndDescriptors(img2)
end = time.time()
print("特征点提取&生成描述运行时间:%.2f秒"%(end-start))
kp_image1 = cv2.drawKeypoints(img1, kp1, None)
kp_image2 = cv2.drawKeypoints(img2, kp2, None)

plt.figure()
plt.imshow(kp_image1)
plt.show()

plt.figure()
plt.imshow(kp_image2)
plt.show()

# 特征点数目显示
print("=========================================")
print("=========================================")
print('queryImage  特征点数目：', des1.shape[0])
print('trainImage 特征点数目：', des2.shape[0])
print("=========================================")
print("=========================================")

# 举例说明kp中的参数信息
for i in range(2):
    print("关键点", i)
    print("数据类型:", type(kp1[i]))
    print("关键点坐标:", kp1[i].pt)
    print("邻域直径:", kp1[i].size)
    print("方向:", kp1[i].angle)
    print("所在的图像金字塔的组:", kp1[i].octave)

print("=========================================")
print("=========================================")

# 初始化并使用FLANN(采用Kd树法；来特征匹配)
"""
FlannBasedMatcher中FLANN的含义是Fast Library forApproximate Nearest Neighbors，从字面意思可知它是一种近似法，
算法更快但是找到的是最近邻近似匹配，所以当我们需要找到一个相对好的匹配但是不需要最佳匹配的时候往往使用FlannBasedMatcher。
当然也可以通过调整FlannBasedMatcher的参数来提高匹配的精度或者提高算法速度，但是相应地算法速度或者算法精度会受到影响.
"""
FLANN_INDEX_KDTREE = 0
index_params = dict(algorithm = FLANN_INDEX_KDTREE, trees = 5)
search_params = dict(checks = 50)
flann = cv2.FlannBasedMatcher(index_params, search_params)
matches = flann.knnMatch(des1, des2, k=2)

# 利用Lowe的参数实验，选出合适的匹配点
good = []
for m, n in matches:
    if m.distance < 0.7 * n.distance:
        good.append(m)

#  匹配对的数目
print("匹配对的数目:", len(good))
print("=========================================")
print("=========================================")


# 求单应性矩阵：单应性矩阵有八个参数，每一个对应的像素点可以产生2个方程(x一个，y一个)，那么至少需要四个像素点就能解出单应性矩阵
if len(good) > MIN_MATCH_COUNT:

    src_pts = np.float32([ kp1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    dst_pts = np.float32([ kp2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)


    H = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)[0]          #用RANSAC方法

    # 在场景图像中绘制检测到的模板
    h, w = img1.shape
    pts = np.float32([[0, 0],
                      [0, h - 1],
                      [w - 1, h - 1],
                      [w - 1, 0]]).reshape(-1, 1, 2)
    dst = cv2.perspectiveTransform(pts, H)                                 #透视变换

    img2 = cv2.polylines(img2, [np.int32(dst)], True, 255, 3, cv2.LINE_AA)

    h1, w1 = img1.shape
    h2, w2 = img2.shape
    nWidth = w1 + w2
    nHeight = max(h1, h2)
    hdif = int((h2 - h1) / 2)
    newimg = np.zeros((nHeight, nWidth, 3), np.uint8)

#image1和透视变换后的image2拼接
    for i in range(3):
        newimg[hdif:hdif + h1, :w1, i] = img1
        newimg[:h2, w1:w1 + w2, i] = img2

    # 绘制SIFT关键点匹配及连线
    for m in good:
        pt1 = (int(kp1[m.queryIdx].pt[0]), int(kp1[m.queryIdx].pt[1] + hdif))
        pt2 = (int(kp2[m.trainIdx].pt[0] + w1), int(kp2[m.trainIdx].pt[1]))
        cv2.line(newimg, pt1, pt2, (255, 0, 0))   #红线

    plt.imshow(newimg)
    plt.show()
else:
    print("Not enough matches are found - %d/%d" % (len(good), MIN_MATCH_COUNT))
