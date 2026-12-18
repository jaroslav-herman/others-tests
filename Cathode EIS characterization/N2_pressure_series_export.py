import matplotlib.pyplot as plt
import wepy.basics as we
import numpy as np

fileN2 = r"C:\Users\Herman\OneDrive - Univerzita Karlova\katodovy oblouk\Preliminary graphs\N2 pressures\PEIS_N2_pressures_2_fit_export.csv"
fileH2 = r"C:\Users\Herman\OneDrive - Univerzita Karlova\katodovy oblouk\Preliminary graphs\H2 pressures\PEIS_H2_pressures_fit_export_fit_export.csv"
dataN2 = we.read_file(fileN2, 0, ',')
dataH2 = we.read_file(fileH2, 0, ',')


groupsN2 = dataN2.groupby('Pressure')
groupsH2 = dataH2.groupby('Flow')
colorsN2 = we.get_colors(len(groupsN2))
colorsH2 = we.get_colors(len(groupsH2))
ks = []
qs = []
for (pressure, group), color in zip(groupsN2, colorsN2):
    x = group['I_mA']
    y = 1/group['R2']
    #plt.plot(x,y, c = color)
    k,q = np.polyfit(x,y,1)
    ks.append(k)
    qs.append(q)
    #plt.plot(x, k*x + q, c = color, ls = '--', label = f'{pressure} bar: y = {k:.3f}x + {q:.3f}')
#plt.show()
print(qs)
#plt.plot(groups.groups.keys(), 2.3/np.array(ks), 'o-')
#plt.xlabel('Pressure (bar)')
#plt.ylabel('Tafel slope anode')
#plt.show()

ks_all = []
qs_all = []
for cut_off in [100,200,300,400,500,600,700,800,900,1000]:
    ks = []
    qs = [] 
    for (pressure, group), color in zip(groupsN2, colorsN2):
        x = group['I_mA']
        y = 1/group['R1']
       # plt.plot(x,y, c = color)
        group = group[group['I_mA'] < cut_off]
        x_fit = group['I_mA']
        y_fit = 1/group['R1']
        k,q = np.polyfit(x_fit,y_fit,1)
        ks.append(k)
        qs.append(q)
      #  plt.plot(x, k*x + q, c = color, ls = '--', label = f'{pressure} bar: y = {k:.3f}x + {q:.3f}')
    #plt.show()

    #plt.plot(groups.groups.keys(), 2.3/np.array(ks), 'o-')
    #plt.xlabel('Pressure (bar)')
    #plt.ylabel('Tafel slope cathode')
    #plt.show()
    ks_all.append(ks)
    qs_all.append(qs)

#for ks in ks_all:
#    plt.plot(2.3/np.array(ks))
#plt.show()


for (pressure,groupH2),(pressure,groupN2),color in zip(groupsH2, groupsN2, colorsH2):
    groupH2 = groupH2.sort_values('I_mA')
    groupN2 = groupN2.sort_values('I_mA')
    x = groupH2['I_mA']
    y = 1/groupH2['R2']
    print(x)
    plt.plot(x,y,':',c=color)
    x = groupN2['I_mA']
    y = 1/groupN2['R1']
    plt.plot(x,y,'--',c = color)
plt.show()