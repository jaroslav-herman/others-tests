import matplotlib.pyplot as plt
import wepy.basics as we
import wepy.iv_curve as weiv

plt.rcParams['text.usetex'] = False
samples = ['518','519','520','526','527']

folder = we.load_folders(r'\\ELECTROLYZER\PEM-WE_measurements\2026/',samples[3])[0]
print(folder)
files = we.load_files(folder,'SV','.mpr')

Es,Is = [],[]

for file in files:
    try:
       data = we.read_file_safe(file)
       Esx, Isx = weiv.IV_curves_data(data,4.84)
       for E,I in zip(Esx,Isx):
            Es.append(E)
            Is.append(I)
    except:
       pass
colors = we.get_colors(len(Es))
for E,I,c in zip(Es,Is,colors):
    plt.plot(E,I,c = c)

plt.show()