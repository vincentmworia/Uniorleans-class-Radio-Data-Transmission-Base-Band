#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# R.WEBER
#18/01/2021
import numpy as np
import matplotlib.pyplot as plt
import scipy.signal as signal
import scipy.io as sio



def serialEmitter(ampl,nbSymb,Tsym,nbBit):
    # le signal de sortie est entre -ampl  et +ampl
    # nbSymb est le nombre de symboles émis
    # Tsym est la durée de chaque symbole (en nombre d'échantillons)
    # nbBit est le nombre de bits par symboles
    # example : emission=serialEmitter(2,1000,10,1)
       
    nbSample = nbSymb * Tsym # nb d'�chantillons générés
    M=2**nbBit  #nb de niveaux d'amplitudes 

    #generation du message
    ##tirage aléatoire des nbSymb symboles sur M valeurs équiréparties  entre -1 et +1
    ak=np.random.randint(M,size=nbSymb) #numero symbole entre 0 et M-1
    ak= ak/(M-1)*2-1 #suite de symboles ramenés entre -1 et +1
    ##generation du signal temporel correspondant (taille nbSample)
    akt=np.zeros(nbSample)
    akt[::Tsym]=ampl*ak; # message temporel brut

    #fitrage emission (pour réduire la bande passante)
    ##choix du filtre d'émission
    filtreEmission=np.ones(Tsym); #pulse rectangulaire
    ##application du filtre
    signalEmission=signal.lfilter(filtreEmission,1,akt)

    plt.figure()
    plt.subplot(211)
    plt.plot(np.arange(nbSample),signalEmission)
    plt.xlabel("time (normalized)")
    plt.ylabel("amplitude (V)")
    plt.title(f"emitted signal : Tsym={Tsym} symbols, power = {np.var(signalEmission):3.2} ")
    plt.subplot(212)
    plt.psd(signalEmission,NFFT=1024,Fs=1)

    return signalEmission

def pipe(signalIn, type):
    if type==0:
        print(f'type {type}: canal sans perte de bande passante normalisée 0.4, 50dB d''attenuation au-delà')
        data=sio.loadmat("rif_166_0_4.mat")
        data=np.squeeze(data['Num'])
        signalOut=signal.filtfilt(data,1,signalIn)
        Pe=np.var(signalOut)
        Pn=0
        snr=np.inf

    elif type==1:
        print(f'type {type}: canal sans perte de bande passante normalisée 0.2, 60dB d''attenuation au-delà')
        data=sio.loadmat("rif_166_0_2.mat")
        data=np.squeeze(data['Num'])
        signalOut=signal.filtfilt(data,1,signalIn)
        Pe=np.var(signalOut)
        Pn=0
        snr=np.inf

    elif type==2:
        print(f'type {type}: canal  sans pertede bande passante normalisée 0.1, 60dB d''attenuation au-delà')
        data=sio.loadmat("rif_166_0_1.mat")
        data=np.squeeze(data['Num'])
        signalOut=signal.filtfilt(data,1,signalIn)
        Pe=np.var(signalOut)
        Pn=0
        snr=np.inf

    elif type==3:
        print(f'type {type}: canal sans perte de bande passante normalisée 0.05, au moins 60dB d''attenuation au-delà')
        data=sio.loadmat("iir_5_0_05.mat")
        a=np.squeeze(data['Num'])
        b=np.squeeze(data['Den'])
        signalOut=signal.filtfilt(a,b,signalIn)
        Pe=np.var(signalOut)
        Pn=0
        snr=np.inf

    elif type==4:
        print(f'type {type}: canal avec perte (10dB), de bande passante normalisée 0.4, 50dB d''attenuation au-delà')
        data=sio.loadmat("rif_166_0_4.mat")
        data=np.squeeze(data['Num'])
        signalOut=signal.filtfilt(data,1,signalIn)/np.sqrt(10)
        Pe=np.var(signalOut)
        Pn=0
        snr=np.inf   

    elif type==5:
        print(f'type {type}: canal sans perte mais avec bruit Pn=0.25')
        data=sio.loadmat("rif_166_0_4.mat")
        data=np.squeeze(data['Num'])
        signalOut=signal.filtfilt(data,1,signalIn)
        Pe=np.var(signalOut)
        signalOut=signalOut+np.random.randn(len(signalIn))*0.5
        Pn=0.25
        snr=10*np.log10(Pe/Pn) 

    elif type==6:
        print(f'type {type}: canal sans perte mais bruit et interference, de bande passante normalisée 0.4, 50dB d''attenuation au-delà')
        data=sio.loadmat("rif_166_0_4.mat")
        data=np.squeeze(data['Num'])
        signalOut=signal.filtfilt(data,1,signalIn)
        Pe=np.var(signalOut)
        t=np.arange(len(signalIn))
        signalOut=signalOut+np.random.randn(len(signalIn))*0.5+0.5*np.sin(2*np.pi*t*0.13584)+0.5*np.sin(2*np.pi*t*0.3784219)
        Pn=0.25+0.25
        snr=10*np.log10(Pe/Pn)    

    else:
        print(f"type {type}: cas non prévu")
        signalOut=signalIn
        Pe=np.var(signalOut)
        Pn=0
        snr=np.inf

    
    print(f"puissance emission : {Pe:3.2f}")
    print(f"puissance perturbation : {Pn:3.2f}")
    plt.figure()
    plt.subplot(211)
    plt.plot(signalIn,label='emission')
    plt.plot(signalOut,label='reception')
    plt.xlabel("time (normalized)")
    plt.ylabel("amplitude (V)")
    plt.title(f"pipe type {type}, Signal to Noise Ratio (SNR) = {snr:3.1f} dB")
    plt.legend()
    plt.subplot(212)
    Pe, freqs=plt.psd(signalIn,NFFT=1024,Fs=1)
    Pr, freqs=plt.psd(signalOut,NFFT=1024,Fs=1)
    #plt.plot(freqs,10*np.log10(np.abs(Pe)**2),label='emission')  
    #plt.plot(freqs,10*np.log10(np.abs(Pr)**2),label='reception')
    plt.xlabel("frequency (normalized)")
    plt.ylabel("power spectrum (dB)")  
    return signalOut


def reception(reference,signalIn,Tsym):
#fitrage reception (pour réduire le bruit)
    filtreDecode=np.ones(int(Tsym/2))*2/Tsym; #pulse rectangulaire
    signalDecode=signal.filtfilt(filtreDecode,1,signalIn)
        
    plt.figure()
   
    plt.subplot(211)
    
    plt.plot(signalIn,label='received signal')
    plt.plot(signalDecode,label='filtered signal')
    plt.plot(reference,label='emitted signal')
    t=np.arange(len(signalDecode))
    plt.xlabel("time (normalized)")
    plt.ylabel("amplitude (V)")
    plt.title(f"processed signal ")
    plt.legend()
   
   
    plt.subplot(212)
    plt.psd(signalIn,NFFT=1024,Fs=1)
    plt.psd(signalDecode,NFFT=1024,Fs=1)
    ##return signalDecode




def decode(signalIn, process,Tsym,sync):
#fitrage reception (pour réduire le bruit)
    ##choix du filtre d'émission
    if process!=0:
        filtreDecode=np.ones(Tsym)/Tsym; #pulse rectangulaire
        signalDecode=signal.lfilter(filtreDecode,1,signalIn)
        signalDecode=signalDecode[int(np.round(Tsym/2)):]  
    ##application du filtre
    else:
        signalDecode=signalIn

    
    plt.figure()
   
    plt.subplot(211)
    plt.plot(signalIn,label='received signal')
    plt.plot(signalDecode,label='filtered signal')
    t=np.arange(len(signalDecode))
    sync=sync % Tsym
    plt.plot(t[sync::Tsym],signalDecode[sync::Tsym],'ro',label='decoded signal')
    plt.hlines(0,t[sync],t[-1],colors='r', linestyles='dashed',label="threshold")
    plt.xlabel("time (normalized)")
    plt.ylabel("amplitude (V)")
    plt.title(f"processed signal ")
    plt.legend()
   
   
    plt.subplot(212)
    plt.psd(signalIn,NFFT=1024,Fs=1)
    plt.psd(signalDecode,NFFT=1024,Fs=1)
    ##return signalDecode



