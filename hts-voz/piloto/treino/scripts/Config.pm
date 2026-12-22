#!/usr/bin/perl
# ----------------------------------------------------------------- #
#           The HMM-Based Speech Synthesis System (HTS)             #
#           developed by HTS Working Group                          #
#           http://hts.sp.nitech.ac.jp/                             #
# ----------------------------------------------------------------- #
#                                                                   #
#  Copyright (c) 2001-2015  Nagoya Institute of Technology          #
#                           Department of Computer Science          #
#                                                                   #
#                2001-2008  Tokyo Institute of Technology           #
#                           Interdisciplinary Graduate School of    #
#                           Science and Engineering                 #
#                                                                   #
# All rights reserved.                                              #
#                                                                   #
# Redistribution and use in source and binary forms, with or        #
# without modification, are permitted provided that the following   #
# conditions are met:                                               #
#                                                                   #
# - Redistributions of source code must retain the above copyright  #
#   notice, this list of conditions and the following disclaimer.   #
# - Redistributions in binary form must reproduce the above         #
#   copyright notice, this list of conditions and the following     #
#   disclaimer in the documentation and/or other materials provided #
#   with the distribution.                                          #
# - Neither the name of the HTS working group nor the names of its  #
#   contributors may be used to endorse or promote products derived #
#   from this software without specific prior written permission.   #
#                                                                   #
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND            #
# CONTRIBUTORS "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES,       #
# INCLUDING, BUT NOT LIMITED TO, THE IMPLIED WARRANTIES OF          #
# MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE          #
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT OWNER OR CONTRIBUTORS #
# BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL,          #
# EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED   #
# TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE,     #
# DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON #
# ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,   #
# OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY    #
# OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE           #
# POSSIBILITY OF SUCH DAMAGE.                                       #
# ----------------------------------------------------------------- #


# Settings ==============================
$fclf        = 'HTS_TTS_ENG';
$fclv        = '1.0';
$dset        = 'RHVoice';
$spkr        = 'luanova';
$qnum        = '001';
$ver         = '1';
$usestraight = '0';

@SET        = ('cmp','dur');
@cmp     = ('mgc','lf0','bap');
@dur        = ('dur');
$ref{'cmp'} = \@cmp;
$ref{'dur'} = \@dur;

%vflr = ('mgc' => '0.01',           # variance floors
         'lf0' => '0.01',
         'bap' => '0.01',
         'dur' => '0.01');

%thr  = ('mgc' => '000',            # minimum likelihood gain in clustering
         'lf0' => '000',
         'bap' => '000',
         'dur' => '000');

%mdlf = ('mgc' => '1.0',            # tree size control param. for MDL
         'lf0' => '1.0',
         'bap' => '1.0',
         'dur' => '1.0');

%mocc = ('mgc' => '10.0',           # minimum occupancy counts
         'lf0' => '10.0',
         'bap' => '10.0',
         'dur' => ' 5.0');

%gam  = ('mgc' => '000',            # stats load threshold
         'lf0' => '000',
         'bap' => '000',
         'dur' => '000');

%t2s  = ('mgc' => 'cmp',            # feature type to mmf conversion
         'lf0' => 'cmp',
         'bap' => 'cmp',
         'dur' => 'dur');

%strb = ('mgc' => '1',     # stream start
         'lf0' => '2',
         'bap' => '5',
         'dur' => '1');

%stre = ('mgc' => '1',     # stream end
         'lf0' => '4',
         'bap' => '5',
         'dur' => '5');

%msdi = ('mgc' => '0',              # msd information
         'lf0' => '1',
         'bap' => '0',
         'dur' => '0');

%strw = ('mgc' => '1.0',            # stream weights
         'lf0' => '1.0',
         'bap' => '0.0',
         'dur' => '1.0');

%ordr = ('mgc' => '31',     # feature order
         'lf0' => '1',
         'bap' => '7',
         'dur' => '5');

%nwin = ('mgc' => '3',      # number of windows
         'lf0' => '3',
         'bap' => '3',
         'dur' => '0');

%nblk = ('mgc' => '3', # number of blocks for transforms
         'lf0' => '1',
         'bap' => '3',
         'dur' => '1');

%band = ('mgc' => '31', # band width for transforms
         'lf0' => '1',
         'bap' => '25',
         'dur' => '0');

%gvthr  = ('mgc' => '000',          # minimum likelihood gain in clustering for GV
           'lf0' => '000',
           'bap' => '000');

%gvmdlf = ('mgc' => '1.0',          # tree size control for GV
           'lf0' => '1.0',
           'bap' => '1.0');

%gvgam  = ('mgc' => '000',          # stats load threshold for GV
           'lf0' => '000',
           'bap' => '000');

%mspfe  = ('mgc' => '1.0');         # emphasis coefficient of modulation spectrum-based postfilter

@slnt = ('pau','h#','brth');        # silent and pause phoneme

#%mdcp = ('dy' => 'd',              # model copy
#         'A'  => 'a',
#         'I'  => 'i',
#         'U'  => 'u',
#         'E'  => 'e',
#         'O'  => 'o');


# Speech Analysis/Synthesis Setting ==============
# speech analysis
$sr = 24000;   # sampling rate (Hz)
$fs = 120; # frame period (point)
$fw = 0.466;   # frequency warping
$gm = 0;      # pole/zero representation weight
$lg = 1;     # use log gain instead of linear gain

# speech synthesis
$pf_mcp = 1.4; # postfiltering factor for mel-cepstrum
$pf_lsp = 0.7; # postfiltering factor for LSP
$fl     = 4096;        # length of impulse response
$co     = 2047;            # order of cepstrum to approximate mel-cepstrum


# Modeling/Generation Setting ==============
# modeling
$nState      = 5;        # number of states
$nIte        = 10;         # number of iterations for embedded training
$beam        = '1500 100 5000'; # initial, inc, and upper limit of beam width
$maxdev      = 10;        # max standard dev coef to control HSMM maximum duration
$mindur      = 5;        # min state duration to be evaluated
$wf          = 5000;        # mixture weight flooring
$initdurmean = 3.0;             # initial mean of state duration
$initdurvari = 10.0;            # initial variance of state duration
$daem        = 0;          # DAEM algorithm based parameter estimation
$daem_nIte   = 10;     # number of iterations of DAEM-based embedded training
$daem_alpha  = 1.0;     # schedule of updating temperature parameter for DAEM

# generation
$pgtype     = 0;     # parameter generation algorithm (0 -> Cholesky,  1 -> MixHidden,  2 -> StateHidden)
$maxEMiter  = 20;  # max EM iteration
$EMepsilon  = 0.0001;  # convergence factor for EM iteration
$useGV      = 1;      # turn on GV
$maxGViter  = 50;  # max GV iteration
$GVepsilon  = 0.0001;  # convergence factor for GV iteration
$minEucNorm = 0.01; # minimum Euclid norm for GV iteration
$stepInit   = 1.0;   # initial step size
$stepInc    = 1.2;    # step size acceleration factor
$stepDec    = 0.5;    # step size deceleration factor
$hmmWeight  = 1.0;  # weight for HMM output prob.
$gvWeight   = 1.0;   # weight for GV output prob.
$optKind    = 'NEWTON';  # optimization method (STEEPEST, NEWTON, or LBFGS)
$nosilgv    = 1;    # GV without silent and pause phoneme
$cdgv       = 1;       # context-dependent GV
$useMSPF    = 0;    # use modulation spectrum-based postfilter
$mspfLength = 25;           # frame length of modulation spectrum-based postfilter (odd number)
$mspfFFTLen = 64;           # FFT length of modulation spectrum-based postfilter (even number)


# Directories & Commands ===============
# project directories
$prjdir = '/home/hatch/workspace/hts-voz/piloto/treino';

# Perl
$PERL = '/usr/bin/perl';

# wc
$WC = '/usr/bin/wc';

# HTS commands
$HCOMPV    = '/home/hatch/workspace/hts-voz/toolchain/bin/HCompV';
$HLIST     = '/home/hatch/workspace/hts-voz/toolchain/bin/HList';
$HINIT     = '/home/hatch/workspace/hts-voz/toolchain/bin/HInit';
$HREST     = '/home/hatch/workspace/hts-voz/toolchain/bin/HRest';
$HEREST    = '/home/hatch/workspace/hts-voz/toolchain/bin/HERest';
$HHED      = '/home/hatch/workspace/hts-voz/toolchain/bin/HHEd';
$HSMMALIGN = '/home/hatch/workspace/hts-voz/toolchain/bin/HSMMAlign';
$HMGENS    = '/home/hatch/workspace/hts-voz/toolchain/bin/HMGenS';
$ENGINE    = '/home/hatch/workspace/hts-voz/toolchain/bin/hts_engine';

# SPTK commands
$X2X          = '/home/hatch/workspace/hts-voz/toolchain/bin/x2x';
$FREQT        = '/home/hatch/workspace/hts-voz/toolchain/bin/freqt';
$C2ACR        = '/home/hatch/workspace/hts-voz/toolchain/bin/c2acr';
$VOPR         = '/home/hatch/workspace/hts-voz/toolchain/bin/vopr';
$VSUM         = '/home/hatch/workspace/hts-voz/toolchain/bin/vsum';
$MC2B         = '/home/hatch/workspace/hts-voz/toolchain/bin/mc2b';
$SOPR         = '/home/hatch/workspace/hts-voz/toolchain/bin/sopr';
$B2MC         = '/home/hatch/workspace/hts-voz/toolchain/bin/b2mc';
$EXCITE       = '/home/hatch/workspace/hts-voz/toolchain/bin/excite';
$LSP2LPC      = '/home/hatch/workspace/hts-voz/toolchain/bin/lsp2lpc';
$MGC2MGC      = '/home/hatch/workspace/hts-voz/toolchain/bin/mgc2mgc';
$MGLSADF      = '/home/hatch/workspace/hts-voz/toolchain/bin/mglsadf';
$MERGE        = '/home/hatch/workspace/hts-voz/toolchain/bin/merge';
$BCP          = '/home/hatch/workspace/hts-voz/toolchain/bin/bcp';
$LSPCHECK     = '/home/hatch/workspace/hts-voz/toolchain/bin/lspcheck';
$MGC2SP       = '/home/hatch/workspace/hts-voz/toolchain/bin/mgc2sp';
$BCUT         = '/home/hatch/workspace/hts-voz/toolchain/bin/bcut';
$VSTAT        = '/home/hatch/workspace/hts-voz/toolchain/bin/vstat';
$NAN          = '/home/hatch/workspace/hts-voz/toolchain/bin/nan';
$DFS          = '/home/hatch/workspace/hts-voz/toolchain/bin/dfs';
$SWAB         = '/home/hatch/workspace/hts-voz/toolchain/bin/swab';
$RAW2WAV      = '/home/hatch/workspace/hts-voz/toolchain/bin/raw2wav';
$FRAME        = '/home/hatch/workspace/hts-voz/toolchain/bin/frame';
$WINDOW       = '/home/hatch/workspace/hts-voz/toolchain/bin/window';
$SPEC         = '/home/hatch/workspace/hts-voz/toolchain/bin/spec';
$TRANSPOSE    = '/home/hatch/workspace/hts-voz/toolchain/bin/transpose';
$PHASE        = '/home/hatch/workspace/hts-voz/toolchain/bin/phase';
$IFFTR        = '/home/hatch/workspace/hts-voz/toolchain/bin/ifftr';

# MATLAB & STRAIGHT
$MATLAB   = ': -nodisplay -nosplash -nojvm';
$STRAIGHT = '';

$NUMPROC = 1;
$NUMPHON = 20;
$NUMCL = 2;

# Switch ================================
$MKEMV = 0; # preparing environments (done, resume)
$HCMPV = 0; # computing a global variance (done, resume)
$IN_RE = 0; # initialization & reestimation (done, resume)
$MMMMF = 0; # making a monophone mmf (done, resume)
$ERST0 = 1; # embedded reestimation (monophone)
$MN2FL = 1; # copying monophone mmf to fullcontext one
$ERST1 = 1; # embedded reestimation (fullcontext)
$CXCL1 = 1; # tree-based context clustering
$ERST2 = 1; # embedded reestimation (clustered)
$UNTIE = 1; # untying the parameter sharing structure
$ERST3 = 1; # embedded reestimation (untied)
$CXCL2 = 1; # tree-based context clustering
$ERST4 = 1; # embedded reestimation (re-clustered)
$FALGN = 1; # forced alignment for no-silent GV
$MCDGV = 1; # making global variance
# $MKUNG = 1; # making unseen models (GV)
# $TMSPF = 1; # training modulation spectrum-based postfilter
# $MKUN1 = 1; # making unseen models (1mix)
# $PGEN1 = 1; # generating speech parameter sequences (1mix)
# $WGEN1 = 1; # synthesizing waveforms (1mix)
$CONVM = 1; # converting mmfs to the hts_engine file format
$ENGIN = 1; # synthesizing waveforms using hts_engine
# $SEMIT = 1; # semi-tied covariance matrices
# $MKUNS = 1; # making unseen models (stc)
# $PGENS = 1; # generating speech parameter sequences (stc)
# $WGENS = 1; # synthesizing waveforms (stc)
# $UPMIX = 1; # increasing the number of mixture components (1mix -> 2mix)
# $ERST5 = 1; # embedded reestimation (2mix)
# $MKUN2 = 1; # making unseen models (2mix)
# $PGEN2 = 1; # generating speech parameter sequences (2mix)
# $WGEN2 = 1; # synthesizing waveforms (2mix)

1;
