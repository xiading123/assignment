# -*- coding: utf-8 -*-
""""""""""""""""""""""""""""
# @Time    : 2024/11/30 16:22
# @Author  : xd
# @Software: PyCharm
"""""""""""""""""""""""""""

import cv2
import numpy as np
import os


def img_show(win_name, img):
    cv2.namedWindow(win_name)
    cv2.imshow(win_name, img)

def detectkeypoints(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    descripter = cv2.SIFT_create()
    (kps, features) = descripter.detectAndCompute(gray, None)
    kps = np.float32([kp.pt for kp in kps])
    return (kps, features)

def match_vis(imageA, imageB, ratio):
    bf = cv2.BFMatcher()
    sift = cv2.SIFT_create()
    kp1, des1 = sift.detectAndCompute(imageA, None)
    kp2, des2 = sift.detectAndCompute(imageB, None)
    matches = bf.knnMatch(des1, des2, k=2)
    good = []
    for m, n in matches:
        if m.distance < ratio * n.distance:
            good.append([m])

    match_result = cv2.drawMatchesKnn(imageB, kp2, imageA, kp1, good, None, flags=2)
    return match_result


def matchKeypoints(kpsA, kpsB, featuresA, featuresB, ratio, reprojThresh):
    matcher = cv2.BFMatcher()

    rawMatches = matcher.knnMatch(featuresA, featuresB, 2)

    matches = []
    for m in rawMatches:
        if len(m) == 2 and m[0].distance < m[1].distance * ratio:
            matches.append((m[0].trainIdx, m[0].queryIdx))

    if len(matches) > 4:
        ptsA = np.float32([kpsA[i] for (_, i) in matches])
        ptsB = np.float32([kpsB[i] for (i, _) in matches])

        (H, status) = cv2.findHomography(ptsA, ptsB, cv2.RANSAC, reprojThresh)

        return (matches, H, status)

def img_Homography(images, ratio, reprojThresh):
    (imageB, imageA) = images

    # detectkeypoints
    (kpsA, featuresA) = detectkeypoints(imageA)
    (kpsB, featuresB) = detectkeypoints(imageB)

    (matches, H, status) = matchKeypoints(kpsA, kpsB, featuresA, featuresB, ratio, reprojThresh)

    vis = match_vis(imageA, imageB, ratio=ratio)
    return vis, H

def MutiHomography_alignment(images, ratio, reprojThresh):
    (image1, image2, image3) = images
    vis1, H1 = img_Homography((image3, image1), ratio, reprojThresh)
    vis2, H2 = img_Homography((image3, image2), ratio, reprojThresh)

    result1 = cv2.warpPerspective(image1, H1, (image1.shape[1], image1.shape[0]))
    cv2.imwrite(os.path.join('Muti_result', 'result1.jpg'), result1)
    result2 = cv2.warpPerspective(image2, H2, (image1.shape[1], image1.shape[0]))
    cv2.imwrite(os.path.join('Muti_result', 'result2.jpg'), result2)
    for i in range(image1.shape[0]):
        for j in range(image1.shape[1]):
            if np.all(result1[i][j]) != 0:
                result2[i][j] = result1[i][j]
    result = result2

    return result, vis1, vis2


def main():
    image1 = cv2.imread(".\img\\hanying\\1.jpg")
    image2 = cv2.imread(".\img\\hanying\\2.jpg")
    image3 = cv2.imread(".\img\\hanying\\3.jpg")
    image1 = cv2.resize(image1, (2048, 1920))
    image2 = cv2.resize(image2, (2048, 1920))
    image3 = cv2.resize(image3, (2048, 1920))
    (result, vis1, vis2) = MutiHomography_alignment([image1, image2, image3], ratio=0.75, reprojThresh=4.0)
    save_vis_dir = "./Muti_vis"
    if not os.path.exists(save_vis_dir):
        os.mkdir(save_vis_dir)
    cv2.imwrite(os.path.join('Muti_vis', 'vis1.jpg'), vis1)
    cv2.imwrite(os.path.join('Muti_vis', 'vis2.jpg'), vis2)
    save_result_dir = "./Muti_result"
    if not os.path.exists(save_result_dir):
        os.mkdir(save_result_dir)
    cv2.imwrite(os.path.join('Muti_result', 'result.jpg'), result)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == '__main__':
    main()