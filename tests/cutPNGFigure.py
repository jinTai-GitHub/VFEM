#输入图片路径，和裁剪后的保存路径
#输入裁剪区域，将png图片裁剪
from PIL import Image
import os

def cutPNGFigure(inputPath, outputPath, x1, y1, x2, y2):
    img = Image.open(inputPath)
    cropped = img.crop((x1, y1, x2, y2))
    cropped.save(outputPath)

if __name__ == "__main__":
    inputList = [
        os.path.join(os.path.dirname(__file__), 'figures/AEM_WFEM_a.png'),
        os.path.join(os.path.dirname(__file__), 'figures/AEM_WFEM_b.png'),
        os.path.join(os.path.dirname(__file__), 'figures/AEM_WFEM_c.png'),
        os.path.join(os.path.dirname(__file__), 'figures/AEM_WFEM_0.png'),
    ]
    outputList = [
        os.path.join(os.path.dirname(__file__), 'figures/AEM_WFEM_a_cropped.png'),
        os.path.join(os.path.dirname(__file__), 'figures/AEM_WFEM_b_cropped.png'),
        os.path.join(os.path.dirname(__file__), 'figures/AEM_WFEM_c_cropped.png'),
        os.path.join(os.path.dirname(__file__), 'figures/AEM_WFEM_0_cropped.png'),
    ]
    #裁剪区域，左上角坐标(x1, y1)，右下角坐标(x2, y2)
    dx = 1600*1.72
    dy = 900*1.42
    x1 = 800
    y1 = 500
    x2 = x1 + dx
    y2 = y1 + dy
    
    for inputPath, outputPath in zip(inputList, outputList):
        cutPNGFigure(inputPath, outputPath, x1, y1, x2, y2)
        print(f"Cropped image saved to {outputPath}")