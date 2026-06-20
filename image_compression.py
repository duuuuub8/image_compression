from PIL import Image , ImageDraw
import numpy as np
import pylab as plt
from scipy.optimize import bisect
from io import BytesIO

def create_striped_imageh(width , height , spacing):
    img = Image.new("RGB" , (width , height) , "black")
    draw = ImageDraw.Draw(img)
    for y in range(0 , height , spacing):
        draw.line([(0 , y) , (width , y)] , fill = "white", width =1)
    img.save("striped_imageh_%d_%d_%d.png" % (width , height , spacing))

def create_striped_imagev(width , height , spacing):
    img = Image.new("RGB" , (width , height) , "black")
    draw = ImageDraw.Draw(img)
    for x in range(0 , width , spacing):
        draw.line([(x , 0) , (x , height)] , fill = "white", width =1)
    img.save("striped_imagev_%d_%d_%d.png" % (width , height , spacing))
    
def create_striped_imaged(width , height , spacing):
    img = Image.new("RGB" , (width , height) , "black")
    draw = ImageDraw.Draw(img)
    for x in range(0 , width , spacing):
        draw.line([(x , 0) , (x , height)] , fill = "white", width =1)
    for y in range(0 , height , spacing):
        draw.line([(0 , y) , (width , y)] , fill = "white", width =1)
    img.save("striped_imaged_%d_%d_%d.png" % (width , height , spacing))

def create_striped_imagesh(width , height , spacing):
    img = Image.new("RGB" , (width , height) , "black")
    draw = ImageDraw.Draw(img)
    for y in range(-20 , height , spacing):
        draw.line([(0 , y + 20) , (width , y)] , fill = "white", width =1)
    img.save("striped_imagesh_%d_%d_%d.png" % (width , height , spacing))

def create_striped_imagesv(width , height , spacing):
    img = Image.new("RGB" , (width , height) , "black")
    draw = ImageDraw.Draw(img)
    for x in range(-20 , width , spacing):
        draw.line([(x + 20 , 0) , (x , height)] , fill = "white", width =1)
    img.save("striped_imagesv_%d_%d_%d.png" % (width , height , spacing))

def compute_fft(image):
    #Load the image in grayscale
    img = Image.open(image).convert("L")
    img_array = np.array (img)
    #Compute 2D FFT, appropriately normalised
    fft_result = np.fft.fft2(img_array)
    power_spectrum = np.abs(fft_result) ** 2.0
    log_power_spectrum = np.log(1.0 + power_spectrum)
    return fft_result , power_spectrum , log_power_spectrum

def compute(img):
    #Load the image in grayscale
    img_array = np.array (img)
    #Compute 2D FFT, appropriately normalised
    fft_result = np.fft.fft2(img_array)
    power_spectrum = np.abs(fft_result) ** 2.0
    log_power_spectrum = np.log(1.0 + power_spectrum)
    return fft_result , power_spectrum , log_power_spectrum

def compute_ifft(fft):
    #Compute inverse 2D FFT, appropriately normalised
    ifft_result = np.fft.ifft2(fft)
    return np.abs(ifft_result)

def plot(image_array , true , fft_result , power_spectrum , log_power_spectrum):
    plt.imshow(image_array , cmap = "gray")
    plt.show()
    
#    plt.imshow(fft_result , cmap = "grey")
#    plt.show()
    
    if true == 1:
        fig , (plt1 , plt2) = plt.subplots(1 , 2)
        plt1.imshow(power_spectrum , cmap = "gray")
        plt2.imshow(log_power_spectrum , cmap = "gray")
        plt.show()

def thresholdfft(fft , T):
    fftthreshold = fft.copy()
    fftthreshold[np.abs(fftthreshold) < T] = 0

    return fftthreshold

def g(T, fft):
    fft_thresholded = fft.copy()

    fft_thresholded[np.abs(fft_thresholded) < T] = 0

    return np.count_nonzero(fft_thresholded)

def h(T, fft, r, M, N):
    return g(T, fft) - (r * M * N)

def solve(fft, r):

    M, N = fft.shape

    hT = lambda T: h(T, fft, r, M, N)

    Tmin = 0
    Tmax = np.max(np.abs(fft))

    T = bisect(hT, Tmin, Tmax)

    return T

create_striped_imageh(100 , 100 , 5)
image_fileh = "striped_imageh_%d_%d_%d.png" % (100 , 100 , 5)
image_arrayh = np.array(Image.open(image_fileh))

create_striped_imagev(100 , 100 , 5)
image_filev = "striped_imagev_%d_%d_%d.png" % (100 , 100 , 5)
image_arrayv = np.array(Image.open(image_filev))

create_striped_imaged(100 , 100 , 5)
image_filed = "striped_imaged_%d_%d_%d.png" % (100 , 100 , 5)
image_arrayd = np.array(Image.open(image_filed))

create_striped_imagesh(100 , 100 , 5)
image_filesh = "striped_imagesh_%d_%d_%d.png" % (100 , 100 , 5)
image_arraysh = np.array(Image.open(image_filesh))

create_striped_imagesv(100 , 100 , 5)
image_filesv = "striped_imagesv_%d_%d_%d.png" % (100 , 100 , 5)
image_arraysv = np.array(Image.open(image_filesv))

image_filef = "funky.png"
image_arrayf = np.array(Image.open(image_filef))

image_fileo = "owl.png"
image_arrayo = np.array(Image.open(image_fileo))

fftf , powerf , logpowerf = compute_fft(image_filef)

ffto , powero , logpowero = compute_fft(image_fileo)
iffto = compute_ifft(ffto)

T10 = solve(ffto , 1/10)
fftTo10 = thresholdfft(ffto , T10)
ifftTo10 = compute_ifft(fftTo10)

T100 = solve(ffto , 1/100)
fftTo100 = thresholdfft(ffto , T100)
ifftTo100 = compute_ifft(fftTo100)

T200 = solve(ffto , 1/200)
fftTo200 = thresholdfft(ffto , T200)
ifftTo200 = compute_ifft(fftTo200)


buffer1 = BytesIO()
original_image = Image.fromarray(image_arrayo.astype(np.uint8))
original_image.save(buffer1, format = "PNG")
original_image_size_bytes = len(buffer1.getvalue())
original_image_size_kilobytes = original_image_size_bytes / 1024

buffer2 = BytesIO()
compressed_image10 = Image.fromarray(ifftTo10.astype(np.uint8))
compressed_image10.save(buffer2, format ="PNG")
compressed_image_size_bytes10 = len(buffer2.getvalue())
compressed_image_size_kilobytes10 = compressed_image_size_bytes10 / 1024

buffer3 = BytesIO()
compressed_image100 = Image.fromarray(ifftTo100.astype(np.uint8))
compressed_image100.save(buffer3, format ="PNG")
compressed_image_size_bytes100 = len(buffer3.getvalue())
compressed_image_size_kilobytes100 = compressed_image_size_bytes100 / 1024

buffer4 = BytesIO()
compressed_image200 = Image.fromarray(ifftTo200.astype(np.uint8))
compressed_image200.save(buffer4, format ="PNG")
compressed_image_size_bytes200 = len(buffer4.getvalue())
compressed_image_size_kilobytes200 = compressed_image_size_bytes200 / 1024


#plot(image_arrayh , 1 , *compute_fft(image_fileh))
#plot(image_arrayv , 1 , *compute_fft(image_filev))
#plot(image_arrayd , 1 , *compute_fft(image_filed))
#plot(image_arraysh , 1 , *compute_fft(image_filesh))
#plot(image_arraysv , 1 , *compute_fft(image_filesv))
#plot(image_arrayf , 1 , *compute_fft(image_filef))
#plot(image_arrayo , 1 , *compute_fft(image_fileo))


print(T10 , "\n")
print(T100 , "\n")
print(T200 , "\n")
print(original_image_size_kilobytes , "\n")
print(compressed_image_size_kilobytes10 , "\n")
print(compressed_image_size_kilobytes100 , "\n")
print(compressed_image_size_kilobytes200 , "\n")
print(compressed_image_size_kilobytes10 / original_image_size_kilobytes)
print(compressed_image_size_kilobytes100 / original_image_size_kilobytes)
print(compressed_image_size_kilobytes200 / original_image_size_kilobytes)

fig , ((plt1 , plt2) , (plt3 , plt4)) = plt.subplots(2 , 2)
plt1.imshow(image_arrayo , cmap = "gray")
plt1.set_title("uncompressed")
plt2.imshow(ifftTo10 , cmap = "gray")
plt2.set_title("r = 1/10")
plt3.imshow(ifftTo100 , cmap = "gray")
plt3.set_title("r = 1/100")
plt4.imshow(ifftTo200 , cmap = "gray")
plt4.set_title("r = 1/200")
fig.tight_layout()
plt.savefig("owlcomp" , bbox_inches = "tight")
plt.show()

fig , (plt1 , plt2)= plt.subplots(1 , 2)
plt1.imshow(logpowerf , cmap = "gray")
plt1.set_title("log power spectrum of funky")
plt2.imshow(logpowero , cmap = "gray")
plt2.set_title("log power spectrum of owl")
plt.savefig("logpowers" , bbox_inches = "tight")
plt.show()

fig , ((plt1 , plt2) , (plt3 , plt4)) = plt.subplots(2 , 2)
plt1.imshow(logpowero , cmap = "gray")
plt1.set_title("uncompressed")
plt2.imshow(compute(ifftTo10)[2] , cmap = "gray")
plt2.set_title("r = 1/10")
plt3.imshow(compute(ifftTo100)[2] , cmap = "gray")
plt3.set_title("r = 1/100")
plt4.imshow(compute(ifftTo200)[2] , cmap = "gray")
plt4.set_title("r = 1/200")
fig.tight_layout()
#plt.savefig("more log powers" , bbox_inches = "tight")
plt.show()










