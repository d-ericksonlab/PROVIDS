#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
LFIA Analyzer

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
import traceback


csv_file = None
writer = None 
current_date = datetime.now().strftime("%Y-%m-%d-%H_%M")  # Format as YYYY-MM-DD-HH_mm

csv_filename = f"/home/ericksonlab/Desktop/app_data/data_{current_date}.csv"  # Generate filename

crop_x_shift = 0 #x

calib_params = [[0.3043,2.353, 2.212, 0.01717], #ER
                [3.913, 4/945, 0.3862, -0.06876], #HER2
                [0.5395, 2.588, 0.7322, -0.01926]] #PR
    
def start_csv():
    # Create and open the CSV file
    global writer, csv_file
    csv_file = open(csv_filename, mode="w", newline="")
    writer = csv.writer(csv_file)
    #Write headers to the CSV file
    assay_type = assay_info.get("-TEST-")
    if assay_type in ["Singleplex"]:
        writer.writerow(["Image Name", "Control Intensity", "Test Intensity", "TC Ratio"])
    elif assay_type in ["Triplex"]:
        writer.writerow([
            "Image Name",
            "Control Intensity, ER", "Test Intensity, ER", "TC Ratio, ER", 
            "Control Intensity, HER2", "Test Intensity, HER2", "TC Ratio, HER2",
            "Control Intensity, PR", "Test Intensity, PR", "TC Ratio, PR"])   
    csv_file.flush()
    

def write_csv(imageName, TC_array):
    global writer,csv_file
    assay_type = assay_info.get("-TEST-")
    if assay_type in ["Singleplex"]:
        writer.writerow([imageName, TC_array[0], TC_array[1], TC_array[2]])
    elif assay_type in ["Triplex"]:
        writer.writerow([
            imageName,
            TC_array[0][0], TC_array[0][1], TC_array[0][2], 
            TC_array[1][0], TC_array[1][1], TC_array[1][2],
            TC_array[2][0], TC_array[2][1], TC_array[2][2]])
        
    csv_file.flush()

def capture_img(imageName):
    LED_on = 'raspi-gpio set 24 dh'
    subprocess.call(LED_on, shell=True)
    capture_image = 'libcamera-still -t 2000 --ev -2 -e jpg -o /home/ericksonlab/Desktop/images/' + imageName + '.jpg'  
    subprocess.call(capture_image, shell=True)
    LED_off = 'raspi-gpio set 24 dl'
    subprocess.call(LED_off, shell=True)

def create_fig(imageName, image_array, corrected_smooth_IP, TC_array, test_num):
    # Save figure for the image
    
    figure_filename = f"/home/ericksonlab/Desktop/app_data/{imageName}_profiles.png"
    assay_type = assay_info.get("-TEST-")
    if assay_type in ["Triplex"]:
        name = ["ER", "HER2", "PR"]
        figure_filename = f"/home/ericksonlab/Desktop/app_data/{imageName}_{name[test_num-1]}_profiles.png"
    
    test_line = TC_array[4] 
    test_peak = TC_array[1]
    control_peak = TC_array[0]
    control_line = TC_array[5]
    
    fig, (ax1, ax2) = plt.subplots(2)
    ax1.imshow(image_array)
    ax1.set(title='Captured LFA image')
    ax2.plot(corrected_smooth_IP)
    ax2.axvspan(test_line - 15, test_line + 15, color= 'red' , alpha= 0.3, label = 'Test Line')
    ax2.text(test_line - 5, test_peak +10 , f'{round(test_peak, 3)}', ha ="right", va = "top")
    ax2.text(control_line - 5, control_peak +10, f'{round(control_peak, 3)}', ha ="right", va = "top")
    ax2.set_xlim(left = 0, right = 1000)
    ax2.set_ylim(bottom = 0, top = 75)
    ax2.grid(True)
    ax2.set(title='Intensity Plot')
    ax2.set_xlabel('Pixel position')
    ax2.set_ylabel('Intensity (AU)')
    ax2.legend()
    plt.savefig(figure_filename, dpi=70)
    plt.close()
    
    
def create_triplex_fig(imageName, corrected_smooth_IP, TC_array):
    # Save figure for the image
    fig, (ax1, ax2, ax3) = plt.subplots(3)
    
    plots = [ax1, ax2, ax3]
    for ax in range(3):
        name = ["ER", "HER2", "PR"]
        figure_filename = f"/home/ericksonlab/Desktop/app_data/{imageName}_profiles.png"
    
        test_line = TC_array[ax][4] 
        test_peak = TC_array[ax][1]
        control_peak = TC_array[ax][0]
        control_line = TC_array[ax][5]
    
        plots[ax].plot(corrected_smooth_IP[ax])
        plots[ax].axvspan(test_line - 15, test_line + 15, color= 'red' , alpha= 0.3, label = 'Test Line')
        plots[ax].text(test_line - 5, test_peak +10 , f'{round(test_peak, 3)}', ha ="right", va = "top")
        plots[ax].text(control_line - 5, control_peak +10 , f'{round(control_peak, 3)}', ha ="right", va = "top")
        plots[ax].set_xlim(left = 0, right = 1000)
        plots[ax].set_ylim(bottom = 0, top = 75)
        plots[ax].grid(True)
        #plots[ax].set(title= f'Intensity Plot {name[ax]}')
        plots[ax].set_xlabel('Pixel position')
        plots[ax].set_ylabel(f'Intensity (AU) {name[ax]}')
        plots[ax].legend()
    plt.tight_layout(pad=0.5, h_pad = 0.5)
        
    plt.savefig(figure_filename, dpi=70)
    plt.close()

def img_preprocess(image, crop_box, channel): 
    cropped_img = np.rot90(np.array(image.crop(crop_box)), 1)
    if channel in [0,1,2]: 
        single_channel_img = cropped_img[:,:,channel]
    else:
        single_channel_img = np.dot(cropped_img[..., :3], [0.2989, 0.5870, 0.1140])
    profile = np.mean(single_channel_img, axis=0)
    smooth_IPG = gaussian_filter(profile, sigma=5)
    
    return cropped_img, smooth_IPG

def process_image(imageName, image_path, test_num):
    global crop_x_shift
    assay_type = assay_info.get("-TEST-")
    
    # Constants for customization/troubleshooting image processing
    line_width = 50
    line_dist = 420
    test_window = 80
    
    if assay_type in ["Triplex"]:
        all_TC_array = []
        all_corrected_smooth_IP = []
    
    crop_x = [450 + crop_x_shift , 1450 + crop_x_shift] 
    crop_y2 = [1810, 2050]
    crop_y3 = [2470, 2710] 
    crop_y1 = [1120, 1360] 
    crop_y = [crop_y1, crop_y2, crop_y3]
    
    for x in test_num:
        # Load and crop image
        image = Image.open(image_path).convert("RGB")
        crop_box = (crop_y[x-1][0], crop_x[0], crop_y[x-1][1], crop_x[1])
        
        image_array, smooth_IPG = img_preprocess(image, crop_box, 3)
        
        search_limit = line_dist + line_width  

        # Find control peak position
        control_peak = np.argmax(smooth_IPG[:search_limit])
        if control_peak > 400:
            extented_limit = search_limit + 200
            control_peak = np.argmax(smooth_IPG[:extented_limit])
        
        max_control = int(control_peak + (line_width / 2) )
        min_control = int(control_peak - (line_width / 2) )

       # Determine test positions for t1 and t2
        min_test_window = max_control + line_dist
        max_test_window = min_test_window + test_window
       
        test_region = smooth_IPG[min_test_window:max_test_window]
       
        test_peak_local = np.argmax(test_region) 
        test_peak = test_peak_local + min_test_window
        max_test = int(test_peak + (line_width / 2) ) 
        min_test = int(test_peak - (line_width / 2)) 
       
        test_background = (min_test_window + max_test_window)// 2
        
        #calculate background intensity
        background_c_t_index = int(max_control + (line_dist // 2))
        background_c_t = np.mean(smooth_IPG[background_c_t_index - 15: background_c_t_index + 15])
       
        # Correct intensity profiles by subtracting background
        corrected_smooth_IP = np.maximum(smooth_IPG - background_c_t, 0)
        
        control_intensity = np.mean(corrected_smooth_IP[min_control + 15:max_control - 15])
        test_intensity = np.mean(corrected_smooth_IP[min_test + 15:max_test - 15])
        TC_value = test_intensity/control_intensity
        
        one_TC_array = [control_intensity, test_intensity,TC_value, test_background, test_peak, control_peak]
        
        create_fig(imageName, image_array, corrected_smooth_IP, one_TC_array, x)
        
        if assay_type in ["Triplex"]:
            all_TC_array.append(one_TC_array)
            all_corrected_smooth_IP.append(corrected_smooth_IP)
    
    
    if assay_type in ["Triplex"]:
        create_triplex_fig(imageName, all_corrected_smooth_IP, all_TC_array)  
        return all_TC_array  
    else:
        return one_TC_array

def estimate_conc(parameters, TC_ratio):
    return(parameters[2]*np.power(((parameters[0]-TC_ratio)/(TC_ratio-parameters[3])), 1/parameters[1]))

def format_results(TC_array):
    assay_type = assay_info.get('-TEST-')
    
    if assay_type == "Singleplex": 
        results = f"""Singleplex Results
        
        TC Ratio: {round(TC_array[2],3)}
        Intensity: {round(TC_array[1],3)}
        
        """

        
    elif assay_type == "Triplex":
        
        est_conc = [estimate_conc(calib_params[0], TC_array[0][2]), 
                    estimate_conc(calib_params[1], TC_array[1][2]), 
                    estimate_conc(calib_params[2], TC_array[2][2])] 
        
        results = f"""Triplex Results
        
        ER TC Ratio: {round(TC_array[0][2],3)}       ER Intensity: {round(TC_array[0][1],3)}
        HER2 TC Ratio: {round(TC_array[1][2],3)}     HER2 Intensity: {round(TC_array[1][1],3)}
        PR TC Ratio: {round(TC_array[2][2],3)}       PR Intensity: {round(TC_array[2][1],3)}
        
        """    
    #Luminal A
        if est_conc[0] > 100  and est_conc[1] > 100 and est_conc[2] < 23: 
            results = f""" Triplex Results
        Subtype: Luminal A
        
        ER TC Ratio: {round(TC_array[0][2],3)}       ER Intensity: {round(est_conc[0],3)} pM
        HER2 TC Ratio: {round(TC_array[1][2],3)}     HER2 Intensity: {round(est_conc[1],3)} pM
        PR TC Ratio: {round(TC_array[2][2],3)}       PR Intensity: {round(est_conc[2],3)} pM
        """
    #Luminal B    
        elif est_conc[0] > 50 and est_conc[0] < 150 and est_conc[1] > 68 and est_conc[1] < 200 and est_conc[2] > 23 and est_conc[2] < 60: 
            results = f""" Triplex Results
            Subtype: Luminal B
        
        ER TC Ratio: {round(TC_array[0][2],3)}       ER Intensity: {round(est_conc[0],3)} pM
        HER2 TC Ratio: {round(TC_array[1][2],3)}     HER2 Intensity: {round(est_conc[1],3)} pM
        PR TC Ratio: {round(TC_array[2][2],3)}       PR Intensity: {round(est_conc[2],3)} pM
        """
    #HER2 Enriched
        elif est_conc[0] < 30  and est_conc[1] < 68 and est_conc[2] > 60: 
            results = f""" Triplex Results
            Subtype: HER2-enriched
        
        ER TC Ratio: {round(TC_array[0][2],3)}       ER Intensity: {round(est_conc[0],3)} pM
        HER2 TC Ratio: {round(TC_array[1][2],3)}     HER2 Intensity: {round(est_conc[1],3)} pM
        PR TC Ratio: {round(TC_array[2][2],3)}       PR Intensity: {round(est_conc[2],3)} pM
        """
    #Triple Negative
        elif est_conc[0] < 30  and est_conc[1] < 68 and est_conc[2] < 23: 
            results = f""" Triplex Results
            Subtype: Potential Triple-Negative 
        
        ER TC Ratio: {round(TC_array[0][2],3)}       ER Intensity: {round(est_conc[0],3)} pM
        HER2 TC Ratio: {round(TC_array[1][2],3)}     HER2 Intensity: {round(est_conc[1],3)} pM
        PR TC Ratio: {round(TC_array[2][2],3)}       PR Intensity: {round(est_conc[2],3)} pM
        """
    #Error? 
        elif est_conc[:] < 0 and est_conc[:] == 'nan' and est_conc[:] == 'inf': 
            results = "Error! Concentrations out of range."
    

    return(results)



#Page 1: Choose Assay Type
def intro_page():
    return[
        [sg.Text('Please Complete Assay Set Up', font=("Helvetica", 24), justification='center', background_color="lightgray", text_color="navy")],
        
        ##Selection Dropdown
        [sg.Text('Select Test:', font=("Helvetica", 20), justification='center', background_color="lightgray", text_color="navy"), 
         sg.Combo(['Singleplex', 'Triplex'], key='-TEST-', readonly=True, size = (10,5), font = ("Helvetica", 18), pad = (10,20))],

        [sg.Button('Next', font='default 20 bold', size=(10, 1), pad=(10, 100))]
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
    "Singleplex": [2],
   
    "Triplex": [1, 2, 3],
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
            TC_array = process_image(imageFileName, '/home/ericksonlab/Desktop/images/' + imageFileName + '.jpg', assay_actions[assay_type])      
    
            write_csv(imageFileName, TC_array)
            result = format_results(TC_array)
            current_page = "Page3"
            window.close()
            window = sg.Window('LFA Analyzer', results_page(imageFileName, result), element_justification='center', background_color="lightgray",
                                grab_anywhere=False, size=(480, 750),finalize=True,no_titlebar=False)
        #except Exception:
            #sg.popup_error("Oops! An error occurred while analyzing the sample. Check selections and try again.", title="Error")
        
        except Exception as e:
            sg.popup_error(f"Error: {e}", title = "Error")
            print("\n---ERROR TRACEBACK ---")
            traceback.print_exc()

    #shift Buttons
    elif event == '-CROP_LEFT-':
        crop_x_shift -= 50
    elif event == '-CROP_RIGHT-':
        crop_x_shift += 50
    

# Close the window
window.close()
