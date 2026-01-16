#-*-coding:GBK -*-
from __future__ import annotations

import argparse
import pathlib
import gradio as gr
import numpy as np

def create_demo_hw1(process):
    with gr.Blocks() as demo:
        gr.Markdown("## 作业一: 图像色相/饱和度/亮度/对比度调整工具")
        with gr.Row():
            with gr.Column():
                input_image = gr.Image(sources=['upload', 'webcam', 'clipboard'], type='numpy', label='输入图像')
                mode = gr.Radio(["色相/饱和度", "亮度/对比度"], label="模式", value="色相/饱和度")
                h_slider = gr.Slider(minimum=-1, maximum=1, label="色相", value=0, step=0.01)
                s_slider = gr.Slider(minimum=-1, maximum=1, label="饱和度", value=0, step=0.01)
                l_slider = gr.Slider(minimum=-1, maximum=1, label="明度", value=0, step=0.01)
                vibrance = gr.Slider(minimum=-1,maximum=1, label="自然饱和度",value=0, step=0.01)
                brightness = gr.Slider(minimum=-1, maximum=1, label="亮度", value=0, step=0.01, visible=False)
                contrast = gr.Slider(minimum=-1, maximum=1, label="对比度", value=0, step=0.01, visible=False)
            with gr.Column():
                with gr.Row():
                    output_image = gr.Image(type='numpy', label='输出图像', interactive=False)
                with gr.Row():
                    r_channel = gr.Image(type='numpy', label='R通道', interactive=False)
                    g_channel = gr.Image(type='numpy', label='G通道', interactive=False)
                    b_channel = gr.Image(type='numpy', label='B通道', interactive=False)
                with gr.Row():
                    h_channel = gr.Image(type='numpy', label='H通道', interactive=False)
                    s_channel = gr.Image(type='numpy', label='S通道', interactive=False)
                    l_channel = gr.Image(type='numpy', label='L通道', interactive=False)

        input_image.change(fn=process, 
                           inputs=[input_image, mode, h_slider, s_slider, l_slider, vibrance, brightness, contrast], 
                           outputs=[output_image, r_channel, g_channel, b_channel, h_channel, s_channel, l_channel])

        def update_mode(mode):
            if mode == "色相/饱和度":
                return (
                    gr.update(visible=True), gr.update(visible=True), gr.update(visible=True), 
                    gr.update(visible=True), gr.update(visible=False), gr.update(visible=False)
                )
            else:
                return (
                    gr.update(visible=False), gr.update(visible=False), gr.update(visible=False), 
                    gr.update(visible=False), gr.update(visible=True), gr.update(visible=True),
                )
        mode.change(update_mode, inputs=[mode], outputs=[h_slider, s_slider, l_slider, vibrance, brightness, contrast])

        def slider_update(slider):
            return slider.release(
                fn=process, 
                inputs=[input_image, mode, h_slider, s_slider, l_slider, vibrance, brightness, contrast], 
                outputs=[output_image, r_channel, g_channel, b_channel, h_channel, s_channel, l_channel]
            )

        slider_update(h_slider)
        slider_update(s_slider)
        slider_update(l_slider)
        slider_update(vibrance)
        slider_update(brightness)
        slider_update(contrast)

    return demo

def create_demo_hw2(process):
    with gr.Blocks() as demo:
        gr.Markdown('## 作业二: 基于GAN的图像生成编辑工具') 
        with gr.Row():
                run_button = gr.Button(value='运行')
        with gr.Row():
            with gr.Column():
                output_image = gr.Image(type='numpy', label='生成图像', interactive=False)  
            with gr.Column():
                edit_image1 = gr.Image(type='numpy', label='变成男性', interactive=False)
        with gr.Row():
            with gr.Column():
                edit_image2 = gr.Image(type='numpy', label='变成女性', interactive=False)
            with gr.Column():
                edit_image3 = gr.Image(type='numpy', label='戴上眼镜', interactive=False)
        run_button.click(fn=process,
                        inputs=None,
                        outputs=[output_image, edit_image1, edit_image2, edit_image3])
    return demo

def create_demo_hw3(process):
    with gr.Blocks() as demo:
        gr.Markdown("## 作业三: 替换屏幕内容工具")
        with gr.Row():
            with gr.Column():
                bg_img = gr.ImageEditor(sources=['upload', 'webcam', 'clipboard'], type='numpy', label='背景图像', 
                                        brush=gr.Brush(default_size=4, colors=["#FF0000"], color_mode="fixed"), eraser=False, layers=False)
                reset_btn = gr.Button('重新选择屏幕的4个顶点位置')
                fg_img = gr.Image(sources=['upload', 'webcam', 'clipboard'], type='numpy', label='前景图像')
                mode = gr.Radio(choices=['Nearest', 'Bilinear', 'Bicubic'], value='Nearest', label='插值方法')
            with gr.Column():
                output_image = gr.Image(type='numpy', label='输出图像', interactive=False)
                run_btn = gr.Button('替换屏幕内容为前景图像')

        def reset_points(bg_img):
            return bg_img["background"]
            
        reset_btn.click(fn=reset_points, inputs=[bg_img], outputs=[bg_img])
        run_btn.click(fn=process, inputs=[bg_img, fg_img, mode], outputs=[output_image])

    return demo

def create_demo_hw4(process):
    with gr.Blocks() as demo:
        gr.Markdown('## 作业四: 图像去噪/锐化/抠图工具') 
        with gr.Row():
            with gr.Column():
                input_image = gr.Image(sources=['upload', 'webcam', 'clipboard'], type='numpy', label='输入图像')
                guided_image = gr.Image(sources=['upload', 'webcam', 'clipboard'], type='numpy', label='引导图像',visible=False)
                mode1 = gr.Radio(choices=['Guided Filter', 'Bilateral Filter'], value='Guided Filter', label='滤波算法')
                mode2 = gr.Radio(choices=['Denoise', 'Sharpen', 'Image matting'], value='Denoise', label='处理方式')
                bilateral_window = gr.Slider(3, 21, step=2, value=9, label='双边滤波窗口大小', visible=False)
                bilateral_sigma_s = gr.Slider(1.0, 20.0, step=0.1, value=4.0, label='双边滤波 sigma_s', visible=False)
                bilateral_sigma_r = gr.Slider(0.01, 1.0, step=0.01, value=0.1, label='双边滤波 sigma_r', visible=False)
                guided_radius = gr.Slider(1, 20, step=1, value=4, label='导向滤波半径', visible=True)
                guided_eps = gr.Slider(1e-5, 0.1, step=1e-5, value=0.01, label='导向滤波 epsilon', visible=True)
                sharpen_ratio = gr.Slider(0.0, 10.0, step=0.1, value=1.0, label='锐化强度', visible=False)
            with gr.Column():
                output_image = gr.Image(type='numpy', label='输出图像', interactive=False)
                run_button = gr.Button(value='运行')

        def update_mode1(mode1, current_mode2):
            if mode1 == 'Guided Filter':
                new_choices = ['Denoise', 'Sharpen', 'Image matting']
                new_value = current_mode2 if current_mode2 in new_choices else 'Denoise'
                need_guided = (new_value == 'Image matting')
                return (
                    gr.update(choices=new_choices, value=new_value),
                    gr.update(visible=need_guided),
                    gr.update(visible=False), gr.update(visible=False), gr.update(visible=False), gr.update(visible=True), gr.update(visible=True)
                )
            else:
                return (
                    gr.update(choices=['Denoise', 'Sharpen'], value='Denoise'),
                    gr.update(value=None, visible=False),
                    gr.update(visible=True), gr.update(visible=True), gr.update(visible=True), gr.update(visible=False), gr.update(visible=False)
                )

        def update_mode2(mode1, mode2):
            need_guided = (mode1 == 'Guided Filter') and (mode2 == 'Image matting')
            need_ratio = (mode2 == 'Sharpen')
            return (gr.update(visible=need_guided), gr.update(visible=need_ratio))


        mode1.change(
            fn=update_mode1,
            inputs=[mode1, mode2],
            outputs=[mode2, guided_image, bilateral_window, bilateral_sigma_s, bilateral_sigma_r, guided_radius, guided_eps]
        )

        mode2.change(
            fn=update_mode2,
            inputs=[mode1, mode2],
            outputs=[guided_image, sharpen_ratio]
        )

        run_button.click(fn=process,
                        inputs=[input_image, guided_image, mode1, mode2, bilateral_window, bilateral_sigma_s, bilateral_sigma_r, guided_radius, guided_eps, sharpen_ratio],
                        outputs=[output_image])
    return demo

def create_demo_hw5(process):
    with gr.Blocks() as demo:
        gr.Markdown('## 作业五: 图像提亮/去雾/风格化工具') 
        with gr.Row():
            with gr.Column():
                input_image = gr.Image(sources=['upload', 'webcam', 'clipboard'], type='numpy', label='输入图像')  
                reference_image = gr.Image(sources=['upload', 'webcam', 'clipboard'], type='numpy', label='参考风格',visible=False)
                mode1 = gr.Radio(choices=['HE', 'CLAHE', 'Dehaze', 'Histogram Matching'], value='HE', label='使用算法')
                mode2 = gr.Radio(choices=['RGB based', 'HSL based'], value='RGB based', label='HE/CLAHE 方法', visible=True)
                s_slider = gr.Slider(minimum=0, maximum=1, label="饱和度", value=0, step=0.05, visible=False)
                b_slider = gr.Slider(minimum=1, maximum=8, label='分块数目', value=1, step=1, visible=False)
                t_slider = gr.Slider(minimum=0.001, maximum=1, label='对比度裁剪阈值', step=0.001, value=0.01, visible=False)
            with gr.Column():
                output_image = gr.Image(type='numpy', label='输出图像', interactive=False)
                run_button = gr.Button(value='运行')

        def update_mode1(mode1, mode2):
            flag = (mode1 == 'CLAHE')
            need_ref = (mode1 == 'Histogram Matching')
            defogg = not (mode1 == 'Dehaze' or mode1 == 'Histogram Matching')
            s_flag = (mode2 == 'HSL based') and (mode1 == 'HE' or mode1 == 'CLAHE')
            return (gr.update(visible=flag), gr.update(visible=flag), gr.update(visible=need_ref), gr.update(visible=defogg), gr.update(visible=s_flag))
        
        def update_mode2(mode1, mode2):
            flag = (mode2 == 'HSL based') and (mode1 == 'HE' or mode1 == 'CLAHE')
            return gr.update(visible=flag)
         
        mode1.change(update_mode1, inputs=[mode1, mode2], outputs=[b_slider, t_slider, reference_image, mode2, s_slider])
        mode2.change(update_mode2, inputs=[mode1, mode2], outputs=[s_slider])

        run_button.click(fn=process,
                        inputs=[input_image, reference_image, mode1, mode2, s_slider, b_slider, t_slider],
                        outputs=[output_image])
    return demo