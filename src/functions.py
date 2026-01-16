#-*-coding:GBK -*-
import numpy as np
import gradio as gr
import cv2
import torch
import torch.nn as nn
import torchvision.utils

def function_hw1(input_image, mode, h_slider, s_slider, l_slider, vibrance, brightness, contrast):
    if input_image is None:
        raise gr.Error('输入错误：在处理之前请先输入一张图像', duration=5)
    
    # 请补充作业1的图像处理代码
    ret = []
    # input_image is BGR
    if mode == "色相/饱和度":
        '''
        色相调整：旋转角度
        饱和度调整：乘法缩放 RGB 立方体中归一化距离的缩放 有可能调不到最大
        明度调整：乘法缩放 RGB 立方体中投影点距离远点距离的缩放
        '''
        # 使用cv2，仅起到与手动实现对比的作用，故直接返回未调整的图片
        # tmp = cv2.cvtColor(input_image, cv2.COLOR_BGR2HLS)
        # hue = tmp[..., 0]
        # saturation = tmp[..., 2]
        # lightness = tmp[..., 1]
        # blue, green, red = np.dsplit(input_image, 3)
        # red = red.squeeze() / 255.0
        # green = green.squeeze() / 255.0
        # blue = blue.squeeze() / 255.0
        # ret.append(input_image)
        # ret.append(red)
        # ret.append(green)
        # ret.append(blue)
        # ret.append(hue)
        # ret.append(saturation)
        # ret.append(lightness)
        # return ret

        # 手动转
        blue, green, red = np.dsplit(input_image, 3)
        red = red.squeeze() / 255.0
        green = green.squeeze() / 255.0
        blue = blue.squeeze() / 255.0
        lightness = (red + green + blue) / 3.0
        saturation = 1 - (3 * np.minimum(red, np.minimum(green, blue))) / (red + blue + green + 1e-8)
        theta = np.arccos((2 * red - green - blue) / (2 * np.sqrt(red * red + green * green + blue * blue - red * green - red * blue - green * blue) + 1e-8))
        mask = (blue > green)
        hue = theta # 弧度制
        hue[mask==True] = (2 * np.pi - theta)[mask==True]

        # 根据指令调整h s l
        hue_update = (hue + h_slider * np.pi) % (2 * np.pi)
        if s_slider > 0:
            saturation_update = (1 - saturation) * s_slider + saturation
        else:
            saturation_update = saturation * (1 + s_slider)
        saturation_update = np.clip(saturation_update, 0.0, 1.0)
        if l_slider > 0:
            lightness_update = (1 - lightness) * l_slider + lightness
        else:
            lightness_update = lightness * (1 + l_slider)
        lightness_update = np.clip(lightness_update, 0.0, 1.0)

        # 计算自然饱和度
        vibrance_factor = vibrance * np.pow(1 - saturation_update, 2.2)

        # 计算新RGB，使用 PPT 公式
        mask_1 = (hue_update < 2 * np.pi / 3) & (hue_update >= 0)
        mask_2 = (hue_update >= 2 * np.pi / 3) & (hue_update < 4 * np.pi / 3)
        mask_3 = (hue_update >= 4 * np.pi / 3) & (hue_update < 2 * np.pi)
        _hue = np.zeros_like(hue_update)
        __hue = np.zeros_like(hue_update)
        _hue[mask_2] = hue_update[mask_2] - 2 * np.pi / 3
        __hue[mask_3] = hue_update[mask_3] - 4 * np.pi / 3
        red_update = np.zeros_like(red)
        green_update = np.zeros_like(green)
        blue_update = np.zeros_like(blue)
        # case 1
        red_update[mask_1==True] = (lightness_update * (1 + (saturation_update * np.cos(hue_update)) / (np.cos(np.pi / 3 - hue_update))))[mask_1==True]
        blue_update[mask_1==True] = (lightness_update * (1 - saturation_update))[mask_1==True]
        green_update[mask_1==True] = (3 * lightness_update - red_update - blue_update)[mask_1==True]
        # case 2
        red_update[mask_2==True] = (lightness_update * (1 - saturation_update))[mask_2==True]
        green_update[mask_2==True] = (lightness_update * (1 + (saturation_update * np.cos(_hue)) / np.cos(np.pi / 3 - _hue)))[mask_2==True]
        blue_update[mask_2==True] = (3 * lightness_update - red_update - green_update)[mask_2==True]
        # case 3
        green_update[mask_3==True] = (lightness_update * (1 - saturation_update))[mask_3==True]
        blue_update[mask_3==True] = (lightness_update * (1 + (saturation_update * np.cos(__hue)) / (np.cos(np.pi / 3 - __hue))))[mask_3==True]
        red_update[mask_3==True] = (3 * lightness_update - green_update - blue_update)[mask_3==True]

        # 计算新RGB，使用其他公式
        # hue_norm = hue_update / (2 * np.pi)
        # h = hue_update * 180.0 / np.pi
        # c = (1 - np.abs(2 * lightness_update - 1)) * saturation_update
        # x = c * (1 - np.abs(((hue_norm * 6) % 2) - 1))
        # m = lightness_update - 0.5 * c
        # masks = [
        #     (h < 60),
        #     (h >= 60) & (h < 120),
        #     (h >= 120) & (h < 180),
        #     (h >= 180) & (h < 240),
        #     (h >= 240) & (h < 300),
        #     (h >= 300) & (h < 360)
        # ]
        # zeros = np.zeros_like(c,  dtype=np.float32)
        # values = [
        #     (c, x, zeros),
        #     (x, c, zeros),
        #     (zeros, c, x),
        #     (zeros, x, c),
        #     (x, zeros, c),
        #     (c, zeros, x)
        # ]
        # red_update = np.zeros_like(red)
        # green_update = np.zeros_like(green)
        # blue_update = np.zeros_like(blue)
        # for mask, (r, g, b) in zip(masks, values):
        #     red_update[mask], green_update[mask], blue_update[mask] = r[mask], g[mask], b[mask]
        # red_update = red_update + m
        # green_update = green_update + m
        # blue_update = blue_update + m

        # 自然饱和度
        gray = 0.299 * red_update + 0.587 * green_update + 0.114 * blue_update
        red_update = red_update + vibrance_factor * (red_update - gray)
        green_update = green_update + vibrance_factor * (green_update - gray)
        blue_update = blue_update + vibrance_factor * (blue_update - gray)

        red_update = np.clip(red_update, 0.0, 1.0)
        green_update = np.clip(green_update, 0.0, 1.0)
        blue_update = np.clip(blue_update, 0.0, 1.0)

        # 得到新图像
        output_image = np.dstack((blue_update, green_update, red_update))
        # output_image = input_image
        ret.append(output_image)
        ret.append(red_update)
        ret.append(green_update)
        ret.append(blue_update)
        hue_update = hue_update / (2 * np.pi) * (180/255)
        ret.append(hue_update)
        ret.append(saturation_update)
        ret.append(lightness_update)
    else:
        # 只需要在RGB通道上处理
        blue, green, red = np.dsplit(input_image, 3)
        red = red.squeeze() / 255.0
        green = green.squeeze() / 255.0
        blue = blue.squeeze() / 255.0

        # 亮度
        # gray = 0.299 * red + 0.587 * green + 0.114 * blue
        # if brightness >= 0:
        #     delta_g = (1 - gray) * brightness
        # else: 
        #     delta_g = gray * brightness
        # red_update = red + 0.299 * delta_g
        # green_update = green + 0.587 * delta_g
        # blue_update = blue + 0.114 * delta_g
        b = brightness * 0.5 # 0.5是根据与photoshop的效果对比，调出的经验值
        red_update = red + b * (1 - 2 * np.abs(red - 0.5))
        green_update = green + b * (1 - 2 * np.abs(green - 0.5))
        blue_update = blue + b * (1 - 2 * np.abs(blue - 0.5))

        # 对比度
        c = contrast * 0.4 # 0.4是根据与photoshop的效果对比，调出的经验值
        red_mean = np.mean(red_update)
        green_mean = np.mean(green_update)
        blue_mean = np.mean(blue_update)
        factor = np.tan((c + 1) * np.pi / 4)
        red_update = red_mean + (red_update - red_mean) * factor
        green_update = green_mean + (green_update - green_mean) * factor
        blue_update = blue_mean + (blue_update - blue_mean) * factor
        # red_update = 0.5 + (red_update - 0.5) * factor
        # green_update = 0.5 + (green_update - 0.5) * factor
        # blue_update = 0.5 + (blue_update - 0.5) * factor

        red_update = np.clip(red_update, 0.0, 1.0)
        green_update = np.clip(green_update, 0.0, 1.0)
        blue_update = np.clip(blue_update, 0.0, 1.0)

        output_image = np.dstack([blue_update, green_update, red_update])
        ret.append(output_image)
        ret.append(red_update)
        ret.append(green_update)
        ret.append(blue_update)

        lightness = (red_update + green_update + blue_update) / 3.0
        saturation = 1 - (3 * np.minimum(red_update, np.minimum(green_update, blue_update))) / (red_update + blue_update + green_update + 1e-8)
        theta = np.arccos((2 * red_update - green_update - blue_update) / (2 * np.sqrt(red_update * red_update + green_update * green_update + blue_update * blue_update - red_update * green_update - red_update * blue_update - green_update * blue_update) + 1e-8))
        mask = (blue_update > green_update)
        hue = theta # 弧度制
        hue[mask==True] = (2 * np.pi - theta)[mask==True]
        hue = hue / (2 * np.pi) * (180/255)
        ret.append(hue)
        ret.append(saturation)
        ret.append(lightness)

    return ret

def function_hw2():
    # 两种功能 一种是随机生成 一种是生成以后编辑（男女 戴眼镜与否）
    # 编辑：先生成一堆图片，然后找相反性质的图片  

    # 请补充作业2的图像处理代码
    average_male = np.array([0.13296018540859222, -0.013156957924365997, 0.07445058226585388, 0.031298376619815826, 0.19025205075740814, -0.007528739515691996, -0.0010920048225671053, 0.1479274332523346, -0.032280344516038895, -0.08022323995828629, -0.08118391782045364, -0.20131924748420715, -0.056114595383405685, 0.011372243985533714, 0.039637383073568344, -0.286210298538208, 0.18488335609436035, -0.11786472797393799, -0.17733179032802582, 0.16119784116744995, 0.04368354752659798, 0.11311180144548416, -0.007883748970925808, -0.011216910555958748, 0.6648268699645996, -0.03951838240027428, -0.019123708829283714, 0.03035152517259121, 0.04550618305802345, -0.1679619997739792, 0.06840529292821884, -0.12296167761087418, -0.3722875118255615, 0.09295624494552612, -0.12677720189094543, -0.0750165581703186, 0.0899643674492836, -0.09253191202878952, -0.09859154373407364, 0.16503189504146576, 0.011821524240076542, -0.16486221551895142, -0.0873074159026146, -0.12251796573400497, 0.09979899972677231, -0.036148473620414734, -0.23356863856315613, 0.09586503356695175, 0.06283456087112427, 0.08768308907747269, 0.39221853017807007, -0.1455291211605072, -0.02038724347949028, -0.11933312565088272, 0.19214166700839996, 0.17352864146232605, 0.03830064460635185, -0.137826606631279, 0.02120310626924038, 0.06387483328580856, -0.1335499882698059, -0.08326680958271027, 0.006680441088974476, -0.05855606868863106, -0.03027684986591339, 0.13989754021167755, 0.15359927713871002, 0.180782750248909, -0.0933384820818901, -0.33678683638572693, -0.019931888207793236, 0.07790929824113846, -0.04642917588353157, 0.20505577325820923, 0.08813069015741348, -0.015505438670516014, 0.018357394263148308, 0.2125093638896942, 0.2929508090019226, 0.1456494778394699, -0.2246517539024353, 0.1607760339975357, -0.02753477543592453, 0.09137578308582306, 0.09530145674943924, 0.0646233782172203, 0.030190279707312584, -0.01879509724676609, -0.13013480603694916, 0.11259548366069794, 0.09358613938093185, 0.13123860955238342, 0.050407540053129196, -0.0014788925182074308, 0.08917124569416046, -0.15321241319179535, 0.036349501460790634, 0.056160468608140945, -0.1955670267343521, 0.09350181370973587], dtype=np.float32).reshape((100, 1, 1))
    average_female = np.array([0.07452844828367233, -0.0628466084599495, 0.058080028742551804, 0.3432416021823883, 0.010109247639775276, 0.2385171353816986, -0.28593847155570984, -0.32475557923316956, -0.14708387851715088, -0.12210346758365631, -0.035221949219703674, 0.14437393844127655, -0.05793753266334534, 0.17561028897762299, -0.014403902925550938, 0.14783376455307007, 0.14261749386787415, -0.1378057897090912, -0.22767598927021027, -0.2848835289478302, 0.16391083598136902, 0.03654002398252487, 0.09503907710313797, 0.07307465374469757, 0.0252493005245924, -0.15152963995933533, 0.009173215366899967, 0.1405663639307022, -0.2092774659395218, 0.2539645731449127, 0.012199982069432735, -0.13464699685573578, -0.05713248625397682, 0.36426734924316406, 0.1611504852771759, -0.04702608659863472, -0.16222070157527924, -0.083951935172081, -0.010164566338062286, 0.12765170633792877, -0.24532106518745422, -0.10424868017435074, -0.328131765127182, -0.19507408142089844, 0.3233110308647156, -0.09275706857442856, 0.25653699040412903, -0.14141063392162323, 0.024712571874260902, -0.09098352491855621, -0.2624627947807312, -0.058687448501586914, 0.2497624158859253, -0.08198203891515732, 0.014829766936600208, -0.22882649302482605, 0.008257566951215267, 0.17379802465438843, 0.1744546890258789, -0.19245441257953644, -0.043106187134981155, 0.3923058807849884, 0.08953848481178284, 0.17037923634052277, -0.06368135660886765, -0.04929549619555473, -0.2443385273218155, -0.4249557554721832, 0.08659673482179642, 0.08461864292621613, 0.038317371159791946, -0.2657626271247864, -0.22297245264053345, 0.1463889330625534, -0.05757979676127434, 0.2246379256248474, -0.045175328850746155, -0.07229207456111908, -0.12594759464263916, -0.0004397135926410556, 0.15848572552204132, -0.05304400250315666, 0.050036683678627014, 0.07809370011091232, 0.10050540417432785, 0.10841041803359985, -0.011716985143721104, 0.08080282807350159, -0.1223941445350647, 0.01364313904196024, -0.24468994140625, 0.13050711154937744, -0.19886426627635956, 0.4511144161224365, 0.07329310476779938, 0.15330182015895844, -0.04268866777420044, -0.20244643092155457, 0.06417907774448395, -0.2057216912508011], dtype=np.float32).reshape((100, 1, 1))

    average_glasses = np.array([-0.4557747542858124, -0.30779480934143066, -0.14750957489013672, -0.37967145442962646, 0.2981571853160858, -0.09817031025886536, -0.15626119077205658, 0.5647131204605103, 0.5061390399932861, -0.3159485459327698, 0.09183736145496368, -0.021819407120347023, 0.023392271250486374, -0.053499992936849594, -0.11863822489976883, 0.2675151526927948, 0.018144065514206886, 0.2085619419813156, -0.15631844103336334, 0.2953208088874817, -0.37431249022483826, 0.66231769323349, -0.1835266649723053, -0.0558498278260231, 0.2759072184562683, -0.5630683302879333, -0.2970300316810608, 0.07933847606182098, 0.029299713671207428, -0.05681430175900459, 0.05661122500896454, 0.6037895679473877, 0.6900713443756104, -0.504389762878418, -0.0943213626742363, -0.11529349535703659, 0.034575626254081726, -0.4498167932033539, -0.03771599754691124, 0.28522828221321106, -0.06212069094181061, 0.6786457896232605, 0.03412898629903793, 0.07296154648065567, 0.28210923075675964, -0.4247319996356964, 0.08234693109989166, 0.14652007818222046, 0.5668202042579651, 0.4603389799594879, -0.1306350827217102, 0.5623739361763, -0.04284605011343956, -0.2207033485174179, 0.08560600876808167, -0.3540859520435333, 0.29867011308670044, 0.2278733253479004, 0.38874924182891846, -0.23223215341567993, 0.26917240023612976, -0.2113807052373886, -0.6640328764915466, 0.2131660133600235, -0.23881186544895172, -0.23365209996700287, -0.032989684492349625, 0.821885883808136, -0.04048924520611763, -0.1727592498064041, 0.018869811668992043, 0.17610396444797516, 0.19877958297729492, -0.17280660569667816, 0.3718986213207245, -0.9186097979545593, -0.34331899881362915, 0.22609686851501465, 0.08137159794569016, -0.363439679145813, -0.38699036836624146, -0.28144243359565735, -0.006037300452589989, 0.24966296553611755, 0.07930784672498703, 0.24154973030090332, -0.15514615178108215, 0.2875334918498993, 0.1570816934108734, 0.4515822231769562, -0.15599890053272247, -0.04014092683792114, -0.011409980244934559, -0.07825915515422821, 0.7797304391860962, -0.08377259969711304, -0.5293008089065552, 0.19185175001621246, -0.12330687791109085, -0.0587422214448452], dtype=np.float32).reshape((100, 1, 1))
    average_no_glasses = np.array([0.009342752397060394, 0.004957768600434065, 0.1775880753993988, -0.07336301356554031, 0.24682337045669556, 0.0816640555858612, -0.028848860412836075, -0.06374779343605042, 0.10160394012928009, -0.09808207303285599, -0.022868068888783455, 0.11182454973459244, 0.08053500950336456, 0.012651940807700157, 0.14266441762447357, -0.04186166077852249, 0.1865164041519165, -0.05919581651687622, -0.07116930931806564, -0.21350286900997162, 0.15231755375862122, 0.05118134617805481, 0.024278925731778145, -0.037537623196840286, -0.11909494549036026, -0.02170678973197937, 0.15944059193134308, 0.027182497084140778, 0.15198424458503723, -0.017226748168468475, -0.044287968426942825, -0.20222856104373932, 0.03716288506984711, 0.03752032667398453, 0.0903104618191719, 0.005224204156547785, 0.03434363007545471, -0.18166418373584747, 0.06557145714759827, -0.1127944216132164, -0.1184806153178215, -0.08210024982690811, 0.035076696425676346, 0.007844447158277035, -0.025301124900579453, -0.030086755752563477, 0.008173529990017414, 0.11381503194570541, -0.14135433733463287, -0.0825669914484024, 0.02772999368607998, -0.214279904961586, 0.15649555623531342, -0.15415452420711517, -0.06806758046150208, 0.04520431160926819, 0.05581711605191231, -0.0414760448038578, -0.03420328348875046, -0.12153873592615128, -0.12089499086141586, 0.14901606738567352, -0.05260052904486656, 0.04861960560083389, -0.06715937703847885, -0.09014017879962921, -0.06244512274861336, -0.06512831896543503, 0.024871177971363068, 0.10998515784740448, -0.013276436366140842, -0.12520334124565125, -0.1569703221321106, 0.08459042012691498, -0.0826883539557457, 0.19928953051567078, -0.10604823380708694, -0.15878836810588837, 0.02960725501179695, -0.03508728742599487, 0.04579969868063927, -0.09290744364261627, -0.0490889847278595, -0.13372285664081573, -0.10379748791456223, -0.14727003872394562, 0.13650353252887726, -0.04623369872570038, -0.1207963228225708, 0.10104744136333466, 0.09673957526683807, -0.22061403095722198, 0.0967642143368721, 0.1807042807340622, 0.03225357457995415, 0.10120142251253128, 0.06946093589067459, 0.19112446904182434, -0.052397340536117554, 0.11042585223913193], dtype=np.float32).reshape((100, 1, 1))

    ngpu = 1
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    seed = torch.randn(64, 100, 1, 1, device=device)
    G =Generator(ngpu).to(device)
    G.load_state_dict(torch.load('./checkpoint/dcgan_checkpoint.pth'))
    
    v_male = torch.from_numpy(average_male - average_female).to(device)
    v_female = torch.from_numpy(average_female - average_male).to(device)
    v_glasses = torch.from_numpy(average_glasses - average_no_glasses).to(device)

    with torch.no_grad():
        outputs = G(seed).detach().cpu()
        edit1 = G(seed + v_male).detach().cpu()
        edit2 = G(seed + v_female).detach().cpu()
        edit3 = G(seed + v_glasses).detach().cpu()
        

    output_image = torchvision.utils.make_grid(outputs, padding=2, normalize=True)
    output_image = output_image.permute(1, 2, 0).numpy()

    edit1_image = torchvision.utils.make_grid(edit1, padding=2, normalize=True)
    edit1_image = edit1_image.permute(1, 2, 0).numpy()

    edit2_image = torchvision.utils.make_grid(edit2, padding=2, normalize=True)
    edit2_image = edit2_image.permute(1, 2, 0).numpy()

    edit3_image = torchvision.utils.make_grid(edit3, padding=2, normalize=True)
    edit3_image = edit3_image.permute(1, 2, 0).numpy()

    return output_image, edit1_image, edit2_image, edit3_image

def function_hw3(bg_image, fg_image, mode):

    def S(x_):
        x = np.abs(x_)
        ret = np.zeros_like(x)
        mask1 = (x <= 1) & (x >= 0)
        mask2 = (x <= 2) & (x > 1)
        ret[mask1] = (1 - 2 * x ** 2 + x ** 3)[mask1]
        ret[mask2] = (4 - 8 * x + 5 * x ** 2 - x ** 3)[mask2]
        return ret

    if bg_image["background"]is None:
        raise gr.Error('输入错误：在处理之前请先输入一张背景图像', duration=5)  
    if fg_image is None:
        raise gr.Error('输入错误：在处理之前请先输入一张前景图像', duration=5)     
    background = bg_image["background"]
    mask_layer = bg_image["layers"][0][:, :, 0] # 因为选择点用了红色 #FF0000
    # print(bg_image["layers"][0].shape)
    # print(background.shape)
    import cv2
    _, binary = cv2.threshold(mask_layer, 127, 255, cv2.THRESH_BINARY)
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(binary)
    centers = [tuple(centroids[i]) for i in range(1, num_labels)]
    # print(centers)
    # print(fg_image.shape)
    if len(centers) != 4:
        raise gr.Error("输入错误：请提供屏幕的四个顶点位置!")

    points = []
    for center in centers:
        x = np.floor(center[0]).astype(int)
        y = np.floor(center[1]).astype(int)
        points.append(np.array([x, y]))
    points = np.array(points)
    # print(points) #centriods返回点的顺序与选择顺序不一样，从图像的左上角开始，按行优先，顺序扫描像素！！！
    
    # 适配返回点的顺序
    if points[0, 0] <= points[1, 0]:
        x_1, y_1 = points[0, :]
        x_2, y_2 = points[1, :]
    else :
        x_1, y_1 = points[1, :]
        x_2, y_2 = points[0, :]
    if points[2, 0] <= points[3, 0]:
        x_3, y_3 = points[3, :] 
        x_4, y_4 = points[2, :]
    else :
        x_3, y_3 = points[2, :]
        x_4, y_4 = points[3, :]


    fg_H = fg_image.shape[0]
    fg_W = fg_image.shape[1]
    b = np.array([0, fg_W - 1, fg_W - 1, 0, 0, 0, fg_H - 1, fg_H - 1])

    A = np.array([
        [x_1, y_1, 1, 0, 0, 0, 0, 0],
        [x_2, y_2, 1, 0, 0, 0, (1 - fg_W) * x_2, (1 - fg_W) * y_2],
        [x_3, y_3, 1, 0, 0, 0, (1 - fg_W) * x_3, (1 - fg_W) * y_3],
        [x_4, y_4, 1, 0, 0, 0, 0, 0],
        [0, 0, 0, x_1, y_1, 1, 0, 0],
        [0, 0, 0, x_2, y_2, 1, 0, 0],
        [0, 0, 0, x_3, y_3, 1, (1 - fg_H) * x_3, (1 - fg_H) * y_3],
        [0, 0, 0, x_4, y_4, 1, (1 - fg_H) * x_4, (1 - fg_H) * y_4]
    ])

    x = np.linalg.solve(A, b)
    # print(x)

    transformation_matrix = np.array([
        [x[0], x[1], x[2]],
        [x[3], x[4], x[5]],
        [x[6], x[7], 1]
    ])

    bg_H = background.shape[0]
    bg_W = background.shape[1]
    
    y_grid, x_grid = np.indices((bg_H, bg_W))
    bg_coords = np.stack([x_grid.ravel(), y_grid.ravel(), np.ones(bg_H * bg_W)], axis=1).T #(3, N)
    transformation_coords = transformation_matrix @ bg_coords

    x_fg = transformation_coords[0] / transformation_coords[2] #(N,)
    y_fg = transformation_coords[1] / transformation_coords[2]

    mask = (x_fg >= 0) & (x_fg <= fg_W - 1) & (y_fg >= 0) & (y_fg <= fg_H - 1)
    mask = mask.reshape(bg_H, bg_W)

    x_fg = np.clip(x_fg, 0, fg_W - 1).reshape(bg_H, bg_W)
    y_fg = np.clip(y_fg, 0, fg_H - 1).reshape(bg_H, bg_W)
    # print(x_fg.shape)

    image = np.zeros_like(background, dtype=np.float64)
    image = image[:, :, :3] #background: (H,W,4)
    # print(image.shape)

    if mode == "Nearest":
        x_fg_int = np.clip(np.round(x_fg).astype(int), 0, fg_W - 1)
        y_fg_int = np.clip(np.round(y_fg).astype(int), 0, fg_H - 1)
        image = fg_image[y_fg_int, x_fg_int]

    elif mode == "Bilinear":
        x0 = np.floor(x_fg).astype(int)
        y0 = np.floor(y_fg).astype(int)
        x1 = np.ceil(x_fg).astype(int)
        y1 = np.ceil(y_fg).astype(int)
        image = ((y1 - y_fg) * (x_fg - x0))[:, :, None] * fg_image[y0, x1] + ((y1 - y_fg) * (x1 - x_fg))[:, :, None] * fg_image[y0, x0] + ((y_fg - y0) * (x_fg - x0))[:, :, None] * fg_image[y1, x1] + ((y_fg - y0) * (x1 - x_fg))[:, :, None] * fg_image[y1, x0]

    elif mode == "Bicubic":
        x0 = np.floor(x_fg).astype(int)
        y0 = np.floor(y_fg).astype(int)
        u = x_fg - x0
        v = y_fg - y0
        for i in range(-1, 3):
            for j in range(-1, 3):
                sx = S(i - u)
                sy = S(j - v)
                xi = np.clip(x0 + i, 0, fg_W - 1)
                yj = np.clip(y0 + j, 0, fg_H - 1)
                image += sx[:, :, None] * sy[:, :, None] * fg_image[yj, xi]
    else:
        raise gr.Error("Mode error!")

    output_image = background
    # print(output_image.shape)
    # print(image.shape)
    image = np.clip(image, 0, 255).astype(int)
    output_image[mask, :3] = image[mask]
    # 请补充作业3的图像处理代码
    return output_image

def function_hw4(input_image, guided_image, mode1, mode2, bilateral_window, bilateral_sigma_s, bilateral_sigma_r, guided_radius, guided_eps, sharpen_ratio):
    if input_image is None:
        raise gr.Error('输入错误：在处理之前请先输入一张图像', duration=5)
    
    def box_filter(img, radius):
        flag = False
        if img.ndim == 2: # 对(H,W,)的 array 兼容
            img = img[..., None]
            flag = True
        image = img.astype(np.float64)
        window_size = radius * 2 + 1
        padded = np.pad(image, ((radius, radius), (radius, radius), (0, 0)), mode="reflect")
        integral = np.cumsum(np.cumsum(padded, axis=0), axis=1)
        integral = np.pad(integral, ((1, 0), (1, 0), (0, 0)), mode="constant")
        total = (integral[window_size:, window_size:, :] - integral[:-window_size, window_size:, :] - integral[window_size:, :-window_size, :] + integral[:-window_size, :-window_size, :])
        mean = total / (window_size * window_size)
        if flag: 
            return mean.squeeze(-1)
        return mean
    
    # 请补充作业4的图像处理代码
    if mode1 == "Bilateral Filter":
        image = input_image.astype(np.float64) / 255.0 
        H, W, C = image.shape
        window_size = bilateral_window
        sigma_s = bilateral_sigma_s
        sigma_r = bilateral_sigma_r
        half = window_size // 2
        output_image = np.zeros_like(image, dtype=np.float64)
        x, y = np.mgrid[-half:half+1, -half:half+1]
        spatial_weight = np.exp(-(x**2 + y**2) / (2 * sigma_s**2))
        # print(spatial_weight.shape)
        for i in range(H):
            for j in range(W):
                i_min, i_max = max(i - half, 0), min(i + half + 1, H)
                j_min, j_max = max(j - half, 0), min(j + half + 1, W)
                region = image[i_min:i_max, j_min:j_max, :]
                x_min, x_max = half - (i - i_min), half + (i_max - i)
                y_min, y_max = half - (j - j_min), half + (j_max - j)
                Gs = spatial_weight[x_min:x_max, y_min:y_max]
                I_dis = np.sqrt(np.sum((region - image[i, j])**2, axis=2))
                Gr = np.exp(-I_dis**2 / (2 * sigma_r**2))
                weight = Gs * Gr
                Wp = np.sum(weight)
                output_image[i, j] = np.sum(region * weight[:, :, None], axis=(0,1)) / Wp
        details = input_image.astype(np.float64) - (output_image * 255)
        output_image = np.clip(output_image * 255, 0, 255).astype(input_image.dtype)
    
    elif mode1 == "Guided Filter":
        radius = guided_radius
        eps = guided_eps
        I = input_image[..., ::-1].astype(np.float64) / 255.0 #BGR -> RGB
        p = I.copy()
        if mode2 == "Image matting":
            I = guided_image[..., ::-1].astype(np.float64) / 255.0

        mean_I = box_filter(I, radius)
        mean_p = box_filter(p, radius)
        Ir, Ig, Ib = I[..., 0], I[..., 1], I[..., 2]
        mean_Ir, mean_Ig, mean_Ib = mean_I[..., 0], mean_I[..., 1], mean_I[..., 2]
        H, W = Ir.shape
        cov_Irr = box_filter(Ir * Ir, radius) - mean_Ir * mean_Ir
        cov_Irg = box_filter(Ir * Ig, radius) - mean_Ir * mean_Ig
        cov_Irb = box_filter(Ir * Ib, radius) - mean_Ir * mean_Ib
        cov_Igg = box_filter(Ig * Ig, radius) - mean_Ig * mean_Ig
        cov_Igb = box_filter(Ig * Ib, radius) - mean_Ig * mean_Ib
        cov_Ibb = box_filter(Ib * Ib, radius) - mean_Ib * mean_Ib
        Sigma = np.empty((H, W, 3, 3), dtype=np.float64)
        Sigma[..., 0, 0], Sigma[..., 0, 1], Sigma[..., 0, 2] = cov_Irr, cov_Irg, cov_Irb
        Sigma[..., 1, 0], Sigma[..., 1, 1], Sigma[..., 1, 2] = cov_Irg, cov_Igg, cov_Igb
        Sigma[..., 2, 0], Sigma[..., 2, 1], Sigma[..., 2, 2] = cov_Irb, cov_Igb, cov_Ibb
        U = np.identity(3, dtype=np.float64)
        coefficient = np.linalg.inv((Sigma + eps * U[None, None, ...]).reshape(-1, 3, 3)).reshape(H, W, 3, 3)
        output_image = np.zeros_like(I, dtype=np.float64)

        for c in range(3):
            pc = p[..., c]
            mean_pc = mean_p[..., c]
            cov_Irpc = box_filter(Ir * pc, radius) - mean_Ir * mean_pc
            cov_Igpc = box_filter(Ig * pc, radius) - mean_Ig * mean_pc
            cov_Ibpc = box_filter(Ib * pc, radius) - mean_Ib * mean_pc
            cov_Ipc = np.stack([cov_Irpc, cov_Igpc, cov_Ibpc], axis=-1)[..., None]
            # print(cov_Igpc.shape)
            # print(cov_Ipc.shape)
            a = np.matmul(coefficient, cov_Ipc).squeeze(-1)
            b = mean_pc - (a[..., 0] * mean_Ir + a[..., 1] * mean_Ig + a[..., 2] * mean_Ib)

            mean_a = box_filter(a, radius)
            mean_b = box_filter(b, radius)

            output_image[..., c] = (mean_a[..., 0] * Ir + mean_a[..., 1] * Ig + mean_a[..., 2] * Ib) + mean_b
        output_image = output_image[..., ::-1] #RGB -> BGR
        details = input_image.astype(np.float64) - output_image * 255.0
        output_image = np.clip(output_image * 255.0, 0, 255)
        output_image = output_image.astype(input_image.dtype)
    else:
        raise gr.Error("Mode error!")
    
    if mode2 == "Denoise" or mode2 == "Image matting":
        return output_image
    elif mode2 == "Sharpen":
        ratio = sharpen_ratio
        sharpen_img = (details * ratio + input_image)
        return np.clip(sharpen_img, 0, 255).astype(input_image.dtype)
    else:
        raise gr.Error("Mode error!")


def function_hw5(input_image, reference_image, mode1, mode2, s_slider, b_slider, t_slider):
    if input_image is None:
        raise gr.Error('输入错误：在处理之前请先输入一张图像', duration=5)

    # 请补充作业5的图像处理代码

    def HE(img, flag=False):
        H, W = img.shape
        if flag:
            flat = (img * 255).astype(np.uint8).ravel()
        else:
            flat = img.astype(np.uint8).ravel()
        hist = np.bincount(flat, minlength=256)
        p = hist / (H * W)
        cdf = np.cumsum(p)
        ret = np.zeros_like(flat)
        ret = 255 * cdf[flat]
        # print(ret)
        if flag:
            ret = (ret / 255.0).reshape(H, W).astype(img.dtype)
            return ret
        else:
            return ret.reshape(H, W).astype(np.uint8)

    def CLAHE(image, block_num, threshold, flag=False):
        if flag:
            img = (image * 255).astype(np.uint8)
        else:
            img = image.astype(np.uint8)
        
        ret = np.zeros_like(image, dtype=np.float64)

        H, W = img.shape
        nx = block_num
        ny = block_num
        h = int(np.ceil(H / ny))
        w = int(np.ceil(W / nx))
        # 计算每个block的映射
        Ts = np.zeros((ny, nx, 256), dtype=np.uint8)
        for y in range(ny):
            y0 = y * h
            y1 = min((y + 1) * h, H)
            for x in range(nx):
                x0 = x * w
                x1 = min((x + 1) * w, W)
                block = img[y0:y1, x0:x1]
                flat = block.ravel()
                total = flat.size
                hist = np.bincount(flat, minlength=256).astype(np.float64)
                clip_val = threshold * total
                excess = np.maximum(hist - clip_val, 0.0).sum()
                hist = np.minimum(hist, clip_val)
                hist += (excess / 256)
                p = hist / total
                cdf = np.cumsum(p)
                Ts[y, x] = (255 * cdf).astype(np.uint8)
        # 插值
        y_start = 0
        for y in range(ny + 1):
            if y == 0:
                sub_h = h // 2
                y0 = 0
                y1 = 0
            elif y == ny:
                sub_h = h // 2
                y0 = ny - 1
                y1 = ny - 1
            else:
                sub_h = h
                y0 = y - 1
                y1 = y

            x_start = 0
            for x in range(nx + 1):
                if x == 0:
                    sub_w = w // 2
                    x0 = 0
                    x1 = 0
                elif x == nx:
                    sub_w = w // 2
                    x0 = nx - 1
                    x1 = nx - 1
                else:
                    sub_w = w
                    x0 = x - 1
                    x1 = x
                # 生成局部坐标
                sub_h = min(sub_h, H - y_start)
                sub_w = min(sub_w, W - x_start)
                if sub_h <= 0 or sub_w <= 0:
                    continue
                ys = np.arange(sub_h)
                xs = np.arange(sub_w)
                yy, xx = np.meshgrid(ys, xs, indexing="ij")
                tx = xx.astype(np.float64) / max(sub_w - 1, 1)
                ty = yy.astype(np.float64) / max(sub_h - 1, 1)
                
                origin = img[y_start : y_start + sub_h, x_start : x_start + sub_w]
                v00 = Ts[y0, x0, origin]
                v10 = Ts[y0, x1, origin]
                v01 = Ts[y1, x0, origin]
                v11 = Ts[y1, x1, origin]
                w00 = (1 - tx) * (1 - ty)
                w10 = tx * (1 - ty)
                w01 = (1 - tx) * ty
                w11 = tx * ty
                sub_ret = v00.astype(np.float64) * w00 + v10.astype(np.float64) * w10 + v01.astype(np.float64) * w01 + v11.astype(np.float64) * w11
                ret[y_start : y_start + sub_h, x_start : x_start + sub_w] = sub_ret
                x_start += sub_w

            y_start += sub_h
        
        if flag:
            ret = (ret / 255.0).astype(image.dtype)
            return ret
        else:
            return ret.astype(np.uint8)
        
    def HM(img, ref):
        Hi, Wi = img.shape
        Hr, Wr = ref.shape
        img_flat = img.astype(np.uint8).ravel()
        ref_flat = ref.astype(np.uint8).ravel()
        ori_hist = np.bincount(img_flat, minlength=256)
        ref_hist = np.bincount(ref_flat, minlength=256)
        ori_p = ori_hist / (Hi * Wi)
        tar_p = ref_hist / (Hr * Wr)
        ori_cdf = np.cumsum(ori_p)
        ref_cdf = np.cumsum(tar_p)
        T = np.interp(ori_cdf, ref_cdf, range(256))
        tar_img = T[img]
        return tar_img.astype(np.uint8)

    def Dark(img):
        blue = img[..., 0].squeeze()
        green = img[..., 1].squeeze()
        red = img[..., 2].squeeze()
        dark = np.minimum(blue, np.minimum(green, red))
        dark = min_filter(dark)
        return dark #(H,W)
    
    def estimate_atmospheric_light(I, dark, top_percent=0.001):
        H, W = dark.shape
        num = max(int(H * W * top_percent), 1)
        flat_idx = np.argsort(dark.ravel())[::-1] #从大到小
        top_idx = flat_idx[:num] #暗通道中的最大候选
        I_flat = I.reshape(-1, 3)
        top_pixels = I_flat[top_idx]
        A = np.average(top_pixels, axis=0)
        return A

    def min_filter(img, window_size=15):
        H, W = img.shape
        ret = np.zeros_like(img, dtype=img.dtype)
        for y in range(H):
            for x in range(W):
                l = max(x - window_size // 2, 0)
                r = min(x + window_size // 2 + 1, W)
                u = max(y - window_size // 2, 0)
                b = min(y + window_size // 2 + 1, H)
                window = img[u:b, l:r]
                ret[y, x] = np.min(window)
        return ret
    
    def box_filter(img, radius):
        flag = False
        if img.ndim == 2: # 对(H,W,)的 array 兼容
            img = img[..., None]
            flag = True
        image = img.astype(np.float64)
        window_size = radius * 2 + 1
        padded = np.pad(image, ((radius, radius), (radius, radius), (0, 0)), mode="reflect")
        integral = np.cumsum(np.cumsum(padded, axis=0), axis=1)
        integral = np.pad(integral, ((1, 0), (1, 0), (0, 0)), mode="constant")
        total = (integral[window_size:, window_size:, :] - integral[:-window_size, window_size:, :] - integral[window_size:, :-window_size, :] + integral[:-window_size, :-window_size, :])
        mean = total / (window_size * window_size)
        if flag: 
            return mean.squeeze(-1)
        return mean

    def guided_filter(input_img, guided):
        radius = 40
        eps = 0.01

        p = input_img.astype(np.float64)
        I = guided[..., ::-1].astype(np.float64)
        Ir, Ig, Ib = I[..., 0], I[..., 1], I[..., 2]

        mean_p = box_filter(p, radius)
        mean_I = box_filter(I, radius)
        mean_Ir, mean_Ig, mean_Ib = mean_I[..., 0], mean_I[..., 1], mean_I[..., 2]

        cov_Ir_p = box_filter(Ir * p, radius) - mean_Ir * mean_p
        cov_Ig_p = box_filter(Ig * p, radius) - mean_Ig * mean_p
        cov_Ib_p = box_filter(Ib * p, radius) - mean_Ib * mean_p

        H, W = Ir.shape
        cov_Irr = box_filter(Ir * Ir, radius) - mean_Ir * mean_Ir
        cov_Irg = box_filter(Ir * Ig, radius) - mean_Ir * mean_Ig
        cov_Irb = box_filter(Ir * Ib, radius) - mean_Ir * mean_Ib
        cov_Igg = box_filter(Ig * Ig, radius) - mean_Ig * mean_Ig
        cov_Igb = box_filter(Ig * Ib, radius) - mean_Ig * mean_Ib
        cov_Ibb = box_filter(Ib * Ib, radius) - mean_Ib * mean_Ib

        Sigma = np.empty((H, W, 3, 3), dtype=np.float64)
        Sigma[..., 0, 0], Sigma[..., 0, 1], Sigma[..., 0, 2] = cov_Irr, cov_Irg, cov_Irb
        Sigma[..., 1, 0], Sigma[..., 1, 1], Sigma[..., 1, 2] = cov_Irg, cov_Igg, cov_Igb
        Sigma[..., 2, 0], Sigma[..., 2, 1], Sigma[..., 2, 2] = cov_Irb, cov_Igb, cov_Ibb

        U = np.identity(3)
        Sigma_inv = np.linalg.inv((Sigma + eps * U[None, None]).reshape(-1, 3, 3)).reshape(H, W, 3, 3)

        cov_Ip = np.stack([cov_Ir_p, cov_Ig_p, cov_Ib_p], axis=-1)[..., None]
        a = np.matmul(Sigma_inv, cov_Ip).squeeze(-1)  # (H,W,3)

        b = mean_p - (a[..., 0] * mean_Ir + a[..., 1] * mean_Ig + a[..., 2] * mean_Ib)

        mean_a = box_filter(a, radius)   # (H,W,3)
        mean_b = box_filter(b, radius)   # (H,W)

        q = (mean_a[..., 0] * Ir + mean_a[..., 1] * Ig + mean_a[..., 2] * Ib) + mean_b

        q = np.clip(q, 0.0, 1.0)

        return q


    if mode1 == "HE":
        if mode2 == 'RGB based':
            b, g, r = np.dsplit(input_image, 3)
            b_update = HE(b.squeeze())
            g_update = HE(g.squeeze())
            r_update = HE(r.squeeze())
            output_image = np.stack([b_update, g_update, r_update], axis=-1)
        elif mode2 == 'HSL based':
            blue, green, red = np.dsplit(input_image, 3)
            blue = blue.squeeze() / 255.0
            green = green.squeeze() / 255.0
            red = red.squeeze() / 255.0

            lightness = (red + green + blue) / 3.0
            saturation = 1 - (3 * np.minimum(red, np.minimum(green, blue))) / (red + blue + green + 1e-8)
            theta = np.arccos((2 * red - green - blue) / (2 * np.sqrt(red * red + green * green + blue * blue - red * green - red * blue - green * blue) + 1e-8))
            mask = (blue > green)
            hue = theta
            hue[mask==True] = (2 * np.pi - theta)[mask==True]

            lightness_update = HE(lightness, flag=True)
            saturation_update = (1 - saturation) * s_slider + saturation
            hue_update = hue
            # 转RGB
            mask_1 = (hue_update < 2 * np.pi / 3) & (hue_update >= 0)
            mask_2 = (hue_update >= 2 * np.pi / 3) & (hue_update < 4 * np.pi / 3)
            mask_3 = (hue_update >= 4 * np.pi / 3) & (hue_update < 2 * np.pi)
            _hue = np.zeros_like(hue_update)
            __hue = np.zeros_like(hue_update)
            _hue[mask_2] = hue_update[mask_2] - 2 * np.pi / 3
            __hue[mask_3] = hue_update[mask_3] - 4 * np.pi / 3
            red_update = np.zeros_like(red)
            green_update = np.zeros_like(green)
            blue_update = np.zeros_like(blue)
            # case 1
            red_update[mask_1==True] = (lightness_update * (1 + (saturation_update * np.cos(hue_update)) / (np.cos(np.pi / 3 - hue_update))))[mask_1==True]
            blue_update[mask_1==True] = (lightness_update * (1 - saturation_update))[mask_1==True]
            green_update[mask_1==True] = (3 * lightness_update - red_update - blue_update)[mask_1==True]
            # case 2
            red_update[mask_2==True] = (lightness_update * (1 - saturation_update))[mask_2==True]
            green_update[mask_2==True] = (lightness_update * (1 + (saturation_update * np.cos(_hue)) / np.cos(np.pi / 3 - _hue)))[mask_2==True]
            blue_update[mask_2==True] = (3 * lightness_update - red_update - green_update)[mask_2==True]
            # case 3
            green_update[mask_3==True] = (lightness_update * (1 - saturation_update))[mask_3==True]
            blue_update[mask_3==True] = (lightness_update * (1 + (saturation_update * np.cos(__hue)) / (np.cos(np.pi / 3 - __hue))))[mask_3==True]
            red_update[mask_3==True] = (3 * lightness_update - green_update - blue_update)[mask_3==True]

            red_update = np.clip(red_update, 0.0, 1.0)
            green_update = np.clip(green_update, 0.0, 1.0)
            blue_update = np.clip(blue_update, 0.0, 1.0)
            output_image = np.stack([blue_update, green_update, red_update], axis=-1)
        else:
            raise gr.Error('Mode error!')
    elif mode1 == "CLAHE":
        if mode2 == 'RGB based':
            b, g, r = np.dsplit(input_image, 3)
            b_update = CLAHE(b.squeeze(), b_slider, t_slider)
            g_update = CLAHE(g.squeeze(), b_slider, t_slider)
            r_update = CLAHE(r.squeeze(), b_slider, t_slider)
            output_image = np.stack([b_update, g_update, r_update], axis=-1)
        elif mode2 == 'HSL based':
            blue, green, red = np.dsplit(input_image, 3)
            blue = blue.squeeze() / 255.0
            green = green.squeeze() / 255.0
            red = red.squeeze() / 255.0

            lightness = (red + green + blue) / 3.0
            saturation = 1 - (3 * np.minimum(red, np.minimum(green, blue))) / (red + blue + green + 1e-8)
            theta = np.arccos((2 * red - green - blue) / (2 * np.sqrt(red * red + green * green + blue * blue - red * green - red * blue - green * blue) + 1e-8))
            mask = (blue > green)
            hue = theta
            hue[mask==True] = (2 * np.pi - theta)[mask==True]

            lightness_update = CLAHE(lightness, block_num=b_slider, threshold=t_slider, flag=True)
            saturation_update = (1 - saturation) * s_slider + saturation
            hue_update = hue
            # 转RGB
            mask_1 = (hue_update < 2 * np.pi / 3) & (hue_update >= 0)
            mask_2 = (hue_update >= 2 * np.pi / 3) & (hue_update < 4 * np.pi / 3)
            mask_3 = (hue_update >= 4 * np.pi / 3) & (hue_update < 2 * np.pi)
            _hue = np.zeros_like(hue_update)
            __hue = np.zeros_like(hue_update)
            _hue[mask_2] = hue_update[mask_2] - 2 * np.pi / 3
            __hue[mask_3] = hue_update[mask_3] - 4 * np.pi / 3
            red_update = np.zeros_like(red)
            green_update = np.zeros_like(green)
            blue_update = np.zeros_like(blue)
            # case 1
            red_update[mask_1==True] = (lightness_update * (1 + (saturation_update * np.cos(hue_update)) / (np.cos(np.pi / 3 - hue_update))))[mask_1==True]
            blue_update[mask_1==True] = (lightness_update * (1 - saturation_update))[mask_1==True]
            green_update[mask_1==True] = (3 * lightness_update - red_update - blue_update)[mask_1==True]
            # case 2
            red_update[mask_2==True] = (lightness_update * (1 - saturation_update))[mask_2==True]
            green_update[mask_2==True] = (lightness_update * (1 + (saturation_update * np.cos(_hue)) / np.cos(np.pi / 3 - _hue)))[mask_2==True]
            blue_update[mask_2==True] = (3 * lightness_update - red_update - green_update)[mask_2==True]
            # case 3
            green_update[mask_3==True] = (lightness_update * (1 - saturation_update))[mask_3==True]
            blue_update[mask_3==True] = (lightness_update * (1 + (saturation_update * np.cos(__hue)) / (np.cos(np.pi / 3 - __hue))))[mask_3==True]
            red_update[mask_3==True] = (3 * lightness_update - green_update - blue_update)[mask_3==True]

            red_update = np.clip(red_update, 0.0, 1.0)
            green_update = np.clip(green_update, 0.0, 1.0)
            blue_update = np.clip(blue_update, 0.0, 1.0)
            output_image = np.stack([blue_update, green_update, red_update], axis=-1)
        else:
            raise gr.Error('Mode error!')
    elif mode1 == 'Dehaze':
        I = input_image.astype(np.float64) / 255.0
        I_dark = Dark(I)
        A = estimate_atmospheric_light(I, I_dark) #(3,)
        # print(A.shape)
        I_ = I / A[None, None, ...]
        t = 1.0 - Dark(I_)
        t = np.clip(guided_filter(t, I), 0.3, 1.0) #避免后续除法数值不稳定
        output_image = (I - A) / t[..., None] + A
        output_image = np.clip(output_image, 0.0, 1.0)

    elif mode1 == "Histogram Matching":
        b, g, r = np.dsplit(input_image, 3)
        b_, g_, r_ = np.dsplit(reference_image, 3)
        b_tar = HM(b.squeeze(), b_.squeeze())
        g_tar = HM(g.squeeze(), g_.squeeze())
        r_tar = HM(r.squeeze(), r_.squeeze())
        output_image = np.stack([b_tar, g_tar, r_tar], axis=-1)
    else:
        raise gr.Error("Mode error!")
    return output_image


nz = 100
ngf = 64
nc = 3

class Generator(nn.Module):
    def __init__(self, ngpu):
        super(Generator, self).__init__()
        self.ngpu = ngpu
        self.main = nn.Sequential(
            # input is Z, going into a convolution. nz x 1 x 1
            nn.ConvTranspose2d(nz, ngf * 8, 4, 1, 0, bias=False),
            nn.BatchNorm2d(ngf * 8),
            nn.ReLU(True),
            # state size. (ngf*8) x 4 x 4
            nn.ConvTranspose2d(ngf * 8, ngf * 4, 4, 2, 1, bias=False),
            nn.BatchNorm2d(ngf * 4),
            nn.ReLU(True),
            # state size. (ngf*4) x 8 x 8
            nn.ConvTranspose2d(ngf * 4, ngf * 2, 4, 2, 1, bias=False),
            nn.BatchNorm2d(ngf * 2),
            nn.ReLU(True),
            # state size. (ngf*2) x 16 x 16
            nn.ConvTranspose2d(ngf * 2, ngf, 4, 2, 1, bias=False),
            nn.BatchNorm2d(ngf),
            nn.ReLU(True),
            # state size. (ngf) x 32 x 32
            nn.ConvTranspose2d(ngf, nc, 4, 2, 1, bias=False),
            nn.Tanh()
            # state size. (nc) x 64 x 64
        )

    def forward(self, input):
        return self.main(input)