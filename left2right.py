# -*- coding: utf-8 -*-
""""""""""""""""""""""""""""
由于cv2.warpPerspective函数存在左视图对右视图转化过程中左部分信息缺失的问题，因此在该py文件中对右视图左部分进行填充后再计算H矩阵，达成对齐效果
"""""""""""""""""""""""""""

import os

import cv2
import numpy as np


def detectkeypoints(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    descripter = cv2.SIFT_create()
    (kps, features) = descripter.detectAndCompute(gray, None)
    kps = np.float32([kp.pt for kp in kps])
    return (kps, features)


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


def img_alignment(images, ratio, reprojThresh):
    (imageB, imageA) = images

    (kpsA, featuresA) = detectkeypoints(imageA)
    (kpsB, featuresB) = detectkeypoints(imageB)

    (matches, H, status) = matchKeypoints(kpsA, kpsB, featuresA, featuresB, ratio, reprojThresh)

    result = cv2.warpPerspective(imageA, H, (imageA.shape[1] + imageA.shape[1], imageA.shape[0]))
    result[0:imageB.shape[0], imageA.shape[1]:imageB.shape[1]] = imageB[0:imageB.shape[0], imageA.shape[1]:imageB.shape[1]]

    vis = match_vis(imageA, imageB, ratio=0.75)
    return result, vis


def img_show(win_name, img):
    cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
    cv2.imshow(win_name, img)

def main():
    image1 = cv2.imread(r".\img\\hanying\\3.jpg")    # template
    image2 = cv2.imread(r".\img\\hanying\\2.jpg")
    image1 = cv2.resize(image1, (2048, 1920))
    image2 = cv2.resize(image2, (2048, 1920))
    image1_pad = np.pad(image1, ((0, 0), (2048, 0), (0, 0)), mode='constant', constant_values=0)
    (result, vis) = img_alignment([image1_pad, image2], ratio=0.75, reprojThresh=4.0)
    # img_show("Keypoint Matches", vis)
    save_vis_dir = "./vis"
    if not os.path.exists(save_vis_dir):
        os.mkdir(save_vis_dir)
    cv2.imwrite(os.path.join('vis', 'vis.jpg'), vis)
    save_result_dir = "./result"
    if not os.path.exists(save_result_dir):
        os.mkdir(save_result_dir)
    cv2.imwrite(os.path.join('result', 'result.jpg'), result)
    # img_show("Result", result)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
