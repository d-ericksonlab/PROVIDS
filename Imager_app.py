#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
LFIA Analyzer: Feverphone 2.0

@author: theopistinikolaou, monalisa
updated: 9/30/2025
"""

import PySimpleGUI as sg
import subprocess
import numpy as np
from PIL import Image
import csv
from datetime import datetime
from scipy.ndimage import gaussian_filter
import matplotlib.pyplot as plt
from sklearn.metrics import r2_score
import os


csv_file = None
writer = None 
current_date = datetime.now().strftime("%Y-%m-%d-%H_%M")  # Format as YYYY-MM-DD-HH_mm

csv_filename = f"/home/ericksonlab/Desktop/app_data/data_{current_date}.csv"  # Generate filename

crop_x_shift = 0 #x
line_distance_t1 = 0 #LASV
line_distance_t2 = 0 #EBOV
line_distance_t3 = 0 #MARV
    
def start_csv():
    # Create and open the CSV file
    global writer, csv_file
    csv_file = open(csv_filename, mode="w", newline="")
    writer = csv.writer(csv_file)
    #Write headers to the CSV file
    assay_type = assay_info.get("-TEST-")
    if assay_type in ["EBOV Singleplex"]:
        writer.writerow(["Image Name", "Control Intensity", "Test Intensity", "TC Ratio"])
    elif assay_type in ["CLE Duplex"]:
        writer.writerow([
            "Image Name",
            "Control Intensity, LASV", "Test Intensity, LASV", "TC Ratio, LASV", 
            "Control Intensity, EBOV", "Test Intensity, EBOV", "TC Ratio, EBOV"])
    elif assay_type in ["CLEM Triplex"]:
        writer.writerow([
            "Image Name",
            "Control Intensity, LASV", "Test Intensity, LASV", "TC Ratio, LASV", 
            "Control Intensity, EBOV", "Test Intensity, EBOV", "TC Ratio, EBOV",
            "Control Intensity, MARV", "Test Intensity, MARV", "TC Ratio, MARV"])   
    csv_file.flush()
    

def write_csv(imageName, TC_array):
    global writer,csv_file
    assay_type = assay_info.get("-TEST-")
    if assay_type in ["EBOV Singleplex"]:
        writer.writerow([imageName, TC_array[0], TC_array[1], TC_array[2]])
    elif assay_type in ["CLE Duplex"]:
        writer.writerow([
            imageName,
            TC_array[0], TC_array[1], TC_array[2], 
            TC_array[3], TC_array[4], TC_array[5]])
    elif assay_type in ["CLEM Triplex"]:
        writer.writerow([
            imageName,
            TC_array[0], TC_array[1], TC_array[2], 
            TC_array[3], TC_array[4], TC_array[5],
            TC_array[6], TC_array[7], TC_array[8]])
        
    csv_file.flush()

def capture_img(imageName):
    LED_on = 'raspi-gpio set 24 dh'
    subprocess.call(LED_on, shell=True)
    capture_image = 'libcamera-still -t 2000 --ev -2 -e jpg -o /home/ericksonlab/Desktop/images/' + imageName + '.jpg'  
    subprocess.call(capture_image, shell=True)
    LED_off = 'raspi-gpio set 24 dl'
    subprocess.call(LED_off, shell=True)

def create_singleplex_fig(imageName, image_array, corrected_smooth_IP, TC_array):
    # Save figure for the image
    
    min_line = TC_array[3][0] - 10
    max_line = TC_array[3][0] + 10
    figure_filename = f"/home/ericksonlab/Desktop/app_data/{imageName}_profiles.png"
    fig, (ax1, ax2) = plt.subplots(2)
    ax1.imshow(image_array)
    ax1.set(title='Captured LFA image')
    ax2.plot(corrected_smooth_IP)
    ax2.axvspan(min_line, max_line, color= 'red' , alpha= 0.3, label = 'Test Line')
    ax2.set_xlim(left = 0, right = 1175)
    ax2.grid(True)
    ax2.set(title='Intensity Plot')
    ax2.set_xlabel('Pixel position')
    ax2.set_ylabel('Intensity (AU)')
    ax2.legend()
    plt.savefig(figure_filename, dpi=70)
    plt.close()
    
def create_duplex_fig(imageName, image_array, corrected_smooth_IP_t2, corrected_smooth_IP_t1, corrected_smooth_IP_c, TC_array): 
    # Save figure for the image
    assay_type = assay_info.get("-TEST-")
    if assay_type in ["CLE Duplex"]:
        profile_length = 1175
        T1_line = TC_array[6][0]
        T2_line = TC_array[6][1]
    elif assay_type in ["CLEM Triplex"]:
        profile_length = 1475
        T1_line = TC_array[9][0]
        T2_line = TC_array[9][1]
        T3_line = TC_array[9][2]
    y_max = max(np.max(corrected_smooth_IP_t1), np.max(corrected_smooth_IP_t2), np.max(corrected_smooth_IP_c)) *1.1
    #round_y_max = int((y_max +4) // 5 * 5)
    step = int(((y_max // 4) + 4) // 5 * 5)
    figure_filename = f"/home/ericksonlab/Desktop/app_data/{imageName}_profiles.png"
    fig, (ax1, ax2, ax3, ax4) = plt.subplots(4, figsize=(6, 7))
    ax1.imshow(image_array)
    ax1.set(title='Captured LFA image')
    ax2.plot(corrected_smooth_IP_t2)
    ax2.axvspan(T2_line - 15, T2_line +15, color="red", alpha= 0.3, label = 'EBOV Test Line')
    ax2.set(xlabel='Pixel position', ylabel='I-GREEN (AU)')
    ax3.plot(corrected_smooth_IP_t1)
    ax3.axvspan(T1_line - 15, T1_line +15, color="blue", alpha= 0.3, label = 'LASV Test Line')        
    ax3.set(xlabel='Pixel position', ylabel='I-RED (AU)')
    ax4.plot(corrected_smooth_IP_c)
    if assay_type in ["CLEM Triplex"]:
        ax4.axvspan(T3_line - 15, T3_line +15, color="grey", alpha= 0.3, label = 'MARV Test Line')
        ax4.legend()
    ax4.set(xlabel='Pixel position', ylabel='I-GREY (AU)')
    for ax in [ax2, ax3, ax4]:
        ax.set_xlim(left = 0, right = profile_length)
        ax.set_ylim(bottom = 0, top = y_max)
        ax.set_yticks(np.arange(0, y_max, step ))
        ax.grid(True)
    ax2.legend()
    ax3.legend()
    plt.savefig(figure_filename, dpi=70)
    plt.close()

def img_preprocess(image, crop_box, channel): 
    cropped_img = np.rot90(np.array(image.crop(crop_box)), 1)
    if channel in [0,1,2]: 
        single_channel_img = cropped_img[:,:,channel]
    else:
        single_channel_img = np.dot(cropped_img[..., :3], [0.2989, 0.5870, 0.1140])
    profile = 255 - np.mean(single_channel_img, axis=0)
    smooth_IPG = gaussian_filter(profile, sigma=5)
    
    return cropped_img, smooth_IPG

def process_EBOV(imageName, image_path):
    global crop_x_shift, line_distance_t1, line_distance_t2, line_distance_t3
    line_distance_t1 = line_distance_t1
    line_distance_t3 = line_distance_t3
    # Constants for customization/troubleshooting image processing
    line_width = 50
    line_dist = 860 + line_distance_t2

    crop_x = [1000 + crop_x_shift , 2175 + crop_x_shift] 
    crop_y = [1710, 1940]
    
    # Load and crop image
    image = Image.open(image_path).convert("RGB")
    crop_box = (crop_y[0], crop_x[0], crop_y[1], crop_x[1])
    
    image_array, smooth_IPG = img_preprocess(image, crop_box, 1)
    
    # Find control peak position
    control_peak = np.argmax(smooth_IPG[:line_dist])
    max_control = int(control_peak + (line_width / 2) )
    min_control = int(control_peak - (line_width / 2) )

    # Determine test position
    min_test = max_control + line_dist
    max_test = min_test + line_width
    test_background = [(min_test + max_test) // 2, min_control]
    
    #calculate background intensity
    background_c_t_index = int(max_control + (line_dist // 2))
    background_c_t = np.mean(smooth_IPG[background_c_t_index - 15: background_c_t_index + 15])
   
    # Correct intensity profiles by subtracting background
    corrected_smooth_IP = np.maximum(smooth_IPG - background_c_t, 0)
    
    control_intensity = np.mean(corrected_smooth_IP[min_control + 15:max_control - 15])
    test_intensity = np.mean(corrected_smooth_IP[min_test + 15:max_test - 15])
    TC_value = test_intensity/control_intensity
    
    TC_array = [control_intensity, test_intensity,TC_value, test_background]
    
    create_singleplex_fig(imageName, image_array, corrected_smooth_IP, TC_array)
    return TC_array



def process_CLE(imageName, image_path):
    global crop_x_shift, line_distance_t1, line_distance_t2, line_distance_t3
    line_distance_t3 = line_distance_t3
    # Constants for image processing
    LINE_WIDTH = 60
    LINE_DIST = 320 + line_distance_t1
    LINE_DIST_T2 = 715 + line_distance_t2 
    CROP_X = [775 + crop_x_shift, 1950 + crop_x_shift]
    CROP_Y = [1710, 1940]
    
    image = Image.open(image_path).convert("RGB")
    crop_box = (CROP_Y[0], CROP_X[0], CROP_Y[1], CROP_X[1])
    
    # Smooth intensity profiles
    _, smooth_IP_t1 = img_preprocess(image, crop_box, 0)
    _, smooth_IP_t2 = img_preprocess(image, crop_box, 1)
    image_array, smooth_IP_c = img_preprocess(image, crop_box, 3)

    profiles = [smooth_IP_t1, smooth_IP_t2, smooth_IP_c]    

    # Find control peak position
    control_peak = np.argmax(smooth_IP_c[:LINE_DIST])
    max_control = int(control_peak + (LINE_WIDTH / 2) )
    min_control = int(control_peak - (LINE_WIDTH / 2) )

    # Determine test positions for t1 and t2
    min_test_t2 = max_control + LINE_DIST_T2
    max_test_t2 = min_test_t2 + LINE_WIDTH
    min_test_t1 = max_control + LINE_DIST
    max_test_t1 = min_test_t1 + LINE_WIDTH
    
    test_background = [(min_test_t1 + max_test_t1)// 2, (min_test_t2 + max_test_t2)// 2, min_control]

    # Calculate background intensities for t1, t2, and control
    # order: red channel, green channel, grey channel
    background = []
    corrected_smooth_IP = []
    for i in profiles:
        background_t1_t2_index = int((max_test_t1 + min_test_t2) // 2)
        background_c_t1_index = int(max_control + (LINE_DIST // 2))
        background_t1_t2 = np.mean(i[background_t1_t2_index - 15: background_t1_t2_index + 15])
        background_c_t1 = np.mean(i[background_c_t1_index - 15: background_c_t1_index + 15])
        background_ave = (background_c_t1 + background_t1_t2) // 2
        background.append(background_ave)
        # Correct intensity profiles by subtracting background
        corrected_IP = np.maximum(i - background_ave, 0)
        corrected_smooth_IP.append(corrected_IP)
        
    # Calculate control and test intensities
    corrected_smooth_IP_t2 = corrected_smooth_IP[1]
    corrected_smooth_IP_t1 = corrected_smooth_IP[0]
    corrected_smooth_IP_c = corrected_smooth_IP[2]
    
    control_intensity = np.mean(corrected_smooth_IP_c[min_control + 15:max_control - 15])
    test_intensity_t2 = np.mean(corrected_smooth_IP_t2[min_test_t2 + 15:max_test_t2 - 15])
    test_intensity_t1 = np.mean(corrected_smooth_IP_t1[min_test_t1 + 15:max_test_t1 - 15])

    # Calculate T/C values
    TC_value_t2 = test_intensity_t2 / control_intensity
    TC_value_t1 = test_intensity_t1 / control_intensity
    
    TC_array = [control_intensity, test_intensity_t1,TC_value_t1, control_intensity, test_intensity_t2,TC_value_t2, test_background]
    
    create_duplex_fig(imageName, image_array, corrected_smooth_IP_t2, corrected_smooth_IP_t1, corrected_smooth_IP_c, TC_array)
    return TC_array

def process_CLEM(imageName, image_path):
    global crop_x_shift, line_distance_t1, line_distance_t2, line_distance_t3
    # Constants for image processing
    LINE_WIDTH = 50
    LINE_DIST = 360 + line_distance_t1
    LINE_DIST_T2 = 730 + line_distance_t2
    LINE_DIST_T3 = 1100 + line_distance_t3
    CROP_X = [975 + crop_x_shift, 2450 + crop_x_shift] 
    CROP_Y = [1710, 1940]
    
    image = Image.open(image_path).convert("RGB")
    crop_box = (CROP_Y[0], CROP_X[0], CROP_Y[1], CROP_X[1])
    
    # Smooth intensity profiles
    _, smooth_IP_t1 = img_preprocess(image, crop_box, 0)
    _, smooth_IP_t2 = img_preprocess(image, crop_box, 1)
    image_array, smooth_IP_c = img_preprocess(image, crop_box, 3)

    profiles = [smooth_IP_t1, smooth_IP_t2, smooth_IP_c]    

    # Find control peak position
    control_peak = np.argmax(smooth_IP_c[:LINE_DIST])
    max_control = int(control_peak + (LINE_WIDTH / 2) )
    min_control = int(control_peak - (LINE_WIDTH / 2) )

    # Determine test positions for t1 and t2
    min_test_t2 = max_control + LINE_DIST_T2
    max_test_t2 = min_test_t2 + LINE_WIDTH
    min_test_t1 = max_control + LINE_DIST
    max_test_t1 = min_test_t1 + LINE_WIDTH
    min_test_t3 = max_control + LINE_DIST_T3
    max_test_t3 = min_test_t3 + LINE_WIDTH
    
    test_background = [(min_test_t1 + max_test_t1)// 2, (min_test_t2 + max_test_t2)// 2, (min_test_t3 + max_test_t3)// 2, min_control]
    # Calculate background intensities for t1, t2, and t3
    # order: red channel, green channel, grey channel
   
    background = []
    corrected_smooth_IP = []
    for i in profiles:
        background_t2_t3_index = int((max_test_t2 + min_test_t3) // 2)
        background_t1_t2_index = int((max_test_t1 + min_test_t2) // 2)
        background_c_t1_index = int(max_control + (LINE_DIST // 2))
        background_t2_t3 = np.mean(i[background_t2_t3_index - 15: background_t2_t3_index + 15])
        background_t1_t2 = np.mean(i[background_t1_t2_index - 15: background_t1_t2_index + 15])
        background_c_t1 = np.mean(i[background_c_t1_index - 15: background_c_t1_index + 15])
        background_ave = (background_c_t1 + background_t1_t2 + background_t2_t3) // 3
        background.append(background_ave)
        # Correct intensity profiles by subtracting background
        corrected_IP = np.maximum(i - background_ave, 0)
        corrected_smooth_IP.append(corrected_IP)
        
    # Calculate control and test intensities
    corrected_smooth_IP_t2 = corrected_smooth_IP[1]
    corrected_smooth_IP_t1 = corrected_smooth_IP[0]
    corrected_smooth_IP_c = corrected_smooth_IP[2]
    
    control_intensity = np.mean(corrected_smooth_IP_c[min_control + 15:max_control - 15])
    test_intensity_t3 = np.mean(corrected_smooth_IP_c[min_test_t3 + 15:max_test_t3 - 15])
    test_intensity_t2 = np.mean(corrected_smooth_IP_t2[min_test_t2 + 15:max_test_t2 - 15])
    test_intensity_t1 = np.mean(corrected_smooth_IP_t1[min_test_t1 + 15:max_test_t1 - 15])

    # Calculate T/C values
    TC_value_t3 = test_intensity_t3 / control_intensity
    TC_value_t2 = test_intensity_t2 / control_intensity
    TC_value_t1 = test_intensity_t1 / control_intensity
    
    TC_array = [control_intensity, test_intensity_t1, TC_value_t1, control_intensity, test_intensity_t2, TC_value_t2, control_intensity, test_intensity_t3, TC_value_t3, test_background]
    
    create_duplex_fig(imageName, image_array, corrected_smooth_IP_t2, corrected_smooth_IP_t1, corrected_smooth_IP_c, TC_array)
    return TC_array

def format_results(TC_array):
    assay_type = assay_info.get('-TEST-')
    if assay_type == "EBOV Singleplex": 
        results = f"""EBOV Singleplex Results
        
        TC Ratio: {round(TC_array[2],3)}
        Intensity: {round(TC_array[1],3)}
        
        Test Line Pixel Position: {TC_array[3][0]} 
        """

    elif assay_type == "CLE Duplex":
        results = f"""CLE Duplex Results
        
        LASV TC Ratio: {round(TC_array[2],3)}       LASV Intensity: {round(TC_array[1],3)}
        EBOV TC Ratio: {round(TC_array[5],3)}       EBOV Intensity: {round(TC_array[4],3)}
        
        Test Line Pixel Position: LASV: {TC_array[6][0]}      EBOV: {TC_array[6][1]}
        """

    elif assay_type == "CLEM Triplex":
        results = f"""CLEM Triplex Results
        
        LASV TC Ratio: {round(TC_array[2],3)}       LASV Intensity: {round(TC_array[1],3)}
        EBOV TC Ratio: {round(TC_array[5],3)}       EBOV Intensity: {round(TC_array[4],3)}
        MARV TC Ratio: {round(TC_array[8],3)}       MARV Intensity: {round(TC_array[7],3)}
        
        Test Line Pixel Position: 
        LASV: {TC_array[9][0]}     EBOV: {TC_array[9][1]}      MARV: {TC_array[9][2]}"""
        
    return results

#Page 1: Choose Assay Type
def intro_page():
    return[
        [sg.Text('Please Complete Assay Set Up', font=("Helvetica", 20), justification='center', background_color="lightgray", text_color="navy")],
        
        ##Selection Dropdown
        [sg.Text('Select Test:', font=("Helvetica", 18), justification='center', background_color="lightgray", text_color="navy"), 
         sg.Combo(['EBOV Singleplex', 'CLE Duplex', 'CLEM Triplex'], key='-TEST-', readonly=True)],

        [sg.Button('Next', font='default 20 bold', size=(10, 1), pad=(10, 20))]
        ]

#Page 2:
def capture_page():
    return[
        [sg.Text("Enter Sample ID:", font=("Helvetica", 16), justification='center', background_color="lightgray", text_color="navy")],
        [sg.Input(key='-INPUT-', size=(20, 8))],  # Input field
        [sg.Button('1', key='-NUM-1', font='default 20 bold', size=(5, 1), pad=(10, 10)),
         sg.Button('2', key='-NUM-2', font='default 20 bold', size=(5, 1), pad=(10, 10)),
         sg.Button('3', key='-NUM-3', font='default 20 bold', size=(5, 1), pad=(10, 10))],
        [sg.Button('4', key='-NUM-4', font='default 20 bold', size=(5, 1), pad=(10, 10)),
         sg.Button('5', key='-NUM-5', font='default 20 bold', size=(5, 1), pad=(10, 10)),
         sg.Button('6', key='-NUM-6', font='default 20 bold', size=(5, 1), pad=(10, 10))],
        [sg.Button('7', key='-NUM-7', font='default 20 bold', size=(5, 1), pad=(10, 10)),
         sg.Button('8', key='-NUM-8', font='default 20 bold', size=(5, 1), pad=(10, 10)),
         sg.Button('9', key='-NUM-9', font='default 20 bold', size=(5, 1), pad=(10, 10))],
        [sg.Button('0', key='-NUM-0', font='default 20 bold', size=(5, 1), pad=(10, 10)),
         sg.Button('Delete', key='-DELETE-', font='default 20 bold', size=(5, 1), pad=(10, 10))],
        [sg.Button('Analyze Sample', font='default 20 bold', size=(15, 1), pad=(10, 20))],
        [sg.Button('Left', key='-CROP_LEFT-', font='default 20 bold', size=(4, 1), pad=(10, 20)),
         sg.Text("Adjust Crop Box", font=("Helvetica", 18), justification='center', background_color="lightgray", text_color="navy"),
         sg.Button('Right', key='-CROP_RIGHT-', font='default 20 bold', size=(4, 1), pad=(10, 20))],
        [sg.Text('Select Test Line to Adjust:', font=("Helvetica", 18), justification='center', background_color="lightgray", text_color="navy"), 
         sg.Combo(['EBOV', 'LASV', 'MARV'], key='-LINE-', readonly=True)],
        [sg.Button('-20', key='-SHIFT_LEFT-', font='default 20 bold', size=(4, 1), pad=(10, 10)),
         sg.Text("Adjust Test Line", font=("Helvetica", 18), justification='center', background_color="lightgray", text_color="navy"),
         sg.Button('+20', key='-SHIFT_RIGHT-', font='default 20 bold', size=(4, 1), pad=(10, 10))],
        #[sg.Button('Save Data', font='default 20 bold', size=(15, 1), pad=(10, 10))],
        [sg.Button('Home', font='default 20 bold', size=(6, 1), pad=(10, 20)),
         sg.Button('Exit', font='default 20 bold', size=(6, 1), pad=(10, 20))]
        ]

#Page 3: 
def results_page(imageName, result):
    return[
        [sg.Text(result, font=("Helvetica", 12), justification='center', background_color="lightgray", text_color="navy")],
        [sg.Image(f"/home/ericksonlab/Desktop/app_data/{imageName}_profiles.png", key = '-PROFILE-IMAGE-')],
        [sg.Button('Next Sample', font='default 15 bold', size=(10, 1), pad=(10, 10)), 
         sg.Button('Home', font='default 15 bold', size=(5, 1), pad=(10, 10)),
         sg.Button('Exit', font='default 15 bold', size=(5, 1), pad=(10, 10))]
        ]

## Set Up front
layout = intro_page()
window = sg.Window("LFA Analyzer", layout, element_justification='center', background_color="lightgray",
                    grab_anywhere=False, size=(480, 750),finalize=True,no_titlebar=False)

current_page = "Page1"
## Set Up back
assay_info = {}
imageFileName = ""

assay_actions = {
    "EBOV Singleplex": process_EBOV,
    "CLE Duplex": process_CLE,
    "CLEM Triplex": process_CLEM,
}

TC_array = []

while True:
    LED_state = 'raspi-gpio set 24 op'
    subprocess.call(LED_state, shell=True)
    event, values = window.read()

    if event == sg.WINDOW_CLOSED or event == 'Exit':
        csv_file.close()
        break

    #window/page navigation
    elif event == "Home" and current_page != "Page1":
           current_page = "Page1"
           window.close()
           window = sg.Window('LFA Analyzer', intro_page(), element_justification='center', background_color="lightgray",
                              grab_anywhere=False, size=(480, 750),finalize=True,no_titlebar=False)

       
    #Navigate to Image Capture Page
    elif event == "Next" and current_page != "Page2":
        # Check if assay type was selected 
        if values.get('-TEST-'):
            assay_info.update(values)  # Save the info
            start_csv()
            current_page = "Page2"
            window.close()
            window = sg.Window('LFA Analyzer', capture_page(), element_justification='center', background_color="lightgray",
                               grab_anywhere=False, size=(480, 750), finalize=True, no_titlebar=False)
        else:
            sg.popup("Error: Assay type not selected.\nPlease select an assay type to proceed.", title="Input Error", font=("Helvetica", 14), background_color="lightgray")
  
        
        
    elif event == "Next Sample" and current_page != "Page2":
        current_page = "Page2"
        window.close()
        window = sg.Window('LFA Analyzer', capture_page(), element_justification='center', background_color="lightgray",
                               grab_anywhere=False, size=(480, 750),finalize=True,no_titlebar=False)
    #Input Buttons
    elif event.startswith('-NUM-'): # Handle buttons that start with '-NUM-'
       digit = event.split('-')[-1]  # Get the last part of the key to identify the number
       values['-INPUT-'] += digit  # Append the digit to the input
       window['-INPUT-'].update(values['-INPUT-'])  # Update the input field
    elif event == '-DELETE-':  # Handle delete button
       current_input = values['-INPUT-']
       values['-INPUT-'] = current_input[:-1]  # Remove the last character
       window['-INPUT-'].update(values['-INPUT-'])  # Update the input field
     
    
    #Image Capture
    elif event == 'Analyze Sample' and current_page != "Page3":
        imageFileName = values['-INPUT-']
        if not imageFileName.strip():
            sg.popup_error("Error: Sample ID cannot be empty", title = "Invalid Input")
            continue
        
        elif imageFileName[-1] == " ":
            sg.popup_error("Error: Sample ID cannot end with a space. \nPlease remove the trailing space.", title = "Invalid Input")
            continue
        try:
            capture_img(imageFileName)
            assay_type = assay_info.get('-TEST-')
            TC_array = assay_actions[assay_type](imageFileName, '/home/ericksonlab/Desktop/images/' + imageFileName + '.jpg')      
            if TC_array[-1][-1] < 0 :
                sg.popup_error("Error: Control Line is cut off, please shift the crop box to the left.", title = "Adjust Crop box")
            elif TC_array[-1][-1] > 210:
                sg.popup_error("Error: Absorption pad is in the ROI, please shift the crop box to the right.", title = "Adjust Crop Box")
            else:
                write_csv(imageFileName, TC_array)
            result = format_results(TC_array)
            current_page = "Page3"
            window.close()
            window = sg.Window('LFA Analyzer', results_page(imageFileName, result), element_justification='center', background_color="lightgray",
                                grab_anywhere=False, size=(480, 750),finalize=True,no_titlebar=False)
        except Exception:
            sg.popup_error("Oops! An error occurred while analyzing the sample. Check selections and try again.", title="Error")
        

    #shift Buttons
    elif event == '-CROP_LEFT-':
        crop_x_shift -= 50
    elif event == '-CROP_RIGHT-':
        crop_x_shift += 50
    elif event == '-SHIFT_LEFT-':
        selected_line = values['-LINE-']
        if selected_line == 'EBOV':
            line_distance_t2 -= 20
        elif selected_line == 'LASV':
            line_distance_t1 -= 20
        elif selected_line == 'MARV':
            line_distance_t3 -= 20
    elif event == '-SHIFT_RIGHT-':
        selected_line = values['-LINE-']
        if selected_line == 'EBOV':
            line_distance_t2 += 20
        elif selected_line == 'LASV':
            line_distance_t1 += 20
        elif selected_line == 'MARV':
            line_distance_t3 += 20




# Close the window
window.close()
