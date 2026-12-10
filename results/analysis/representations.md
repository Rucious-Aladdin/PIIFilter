# Inside BERT: how far noise moves a PII value, layer by layer

Normalized similarity of the clean and the noisy vector of the same value (1: unchanged, 0: no closer than another value of the same label), at the embeddings (L0) and after each of the 4 layers. 2000 examples per test set; fine-tuned versions: mean of three seeds. See experiments/analyze/representations.py.

## ai4privacy, typo

| Model | values | L0 | L1 | L2 | L3 | L4 |
|---|---|---:|---:|---:|---:|---:|
| BERT (original) | edited (628) | 0.574 | 0.652 | 0.702 | 0.770 | 0.755 |
| BERT (original) | context (2504) | 0.961 | 0.942 | 0.935 | 0.928 | 0.917 |
| (a) clean | edited (628) | 0.576 | 0.659 | 0.712 | 0.717 | 0.565 |
| (a) clean | context (2504) | 0.959 | 0.937 | 0.924 | 0.916 | 0.905 |
| (b) clean+noisy | edited (628) | 0.576 | 0.660 | 0.727 | 0.764 | 0.721 |
| (b) clean+noisy | context (2504) | 0.960 | 0.939 | 0.929 | 0.925 | 0.937 |

## ai4privacy, space

| Model | values | L0 | L1 | L2 | L3 | L4 |
|---|---|---:|---:|---:|---:|---:|
| BERT (original) | edited (399) | 0.601 | 0.661 | 0.681 | 0.687 | 0.591 |
| BERT (original) | context (2733) | 0.947 | 0.934 | 0.926 | 0.917 | 0.898 |
| (a) clean | edited (399) | 0.601 | 0.660 | 0.682 | 0.622 | 0.439 |
| (a) clean | context (2733) | 0.946 | 0.930 | 0.918 | 0.902 | 0.870 |
| (b) clean+noisy | edited (399) | 0.603 | 0.667 | 0.705 | 0.684 | 0.586 |
| (b) clean+noisy | context (2733) | 0.946 | 0.932 | 0.925 | 0.919 | 0.926 |

## ai4privacy, case

| Model | values | L0 | L1 | L2 | L3 | L4 |
|---|---|---:|---:|---:|---:|---:|
| BERT (original) | edited (1361) | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| BERT (original) | context (1763) | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| (a) clean | edited (1361) | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| (a) clean | context (1763) | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| (b) clean+noisy | edited (1361) | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| (b) clean+noisy | context (1763) | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |

## ai4privacy, punct

| Model | values | L0 | L1 | L2 | L3 | L4 |
|---|---|---:|---:|---:|---:|---:|
| BERT (original) | context (2981) | 0.983 | 0.972 | 0.952 | 0.943 | 0.942 |
| (a) clean | context (2981) | 0.982 | 0.969 | 0.950 | 0.928 | 0.934 |
| (b) clean+noisy | context (2981) | 0.982 | 0.970 | 0.949 | 0.927 | 0.936 |

## ai4privacy, number

| Model | values | L0 | L1 | L2 | L3 | L4 |
|---|---|---:|---:|---:|---:|---:|
| BERT (original) | edited (364) | 0.715 | 0.719 | 0.684 | 0.562 | 0.357 |
| BERT (original) | context (621) | 0.989 | 0.983 | 0.984 | 0.985 | 0.984 |
| (a) clean | edited (364) | 0.711 | 0.682 | 0.613 | 0.393 | -0.031 |
| (a) clean | context (621) | 0.988 | 0.981 | 0.980 | 0.985 | 0.991 |
| (b) clean+noisy | edited (364) | 0.710 | 0.707 | 0.692 | 0.703 | 0.713 |
| (b) clean+noisy | context (621) | 0.989 | 0.981 | 0.981 | 0.986 | 0.992 |

## ai4privacy, mixed

| Model | values | L0 | L1 | L2 | L3 | L4 |
|---|---|---:|---:|---:|---:|---:|
| BERT (original) | edited (716) | 0.811 | 0.836 | 0.840 | 0.839 | 0.791 |
| BERT (original) | context (2416) | 0.972 | 0.961 | 0.951 | 0.943 | 0.935 |
| (a) clean | edited (716) | 0.812 | 0.832 | 0.832 | 0.790 | 0.690 |
| (a) clean | context (2416) | 0.971 | 0.959 | 0.946 | 0.930 | 0.923 |
| (b) clean+noisy | edited (716) | 0.812 | 0.837 | 0.850 | 0.855 | 0.853 |
| (b) clean+noisy | context (2416) | 0.971 | 0.960 | 0.949 | 0.937 | 0.944 |

## Nemotron-PII, typo

| Model | values | L0 | L1 | L2 | L3 | L4 |
|---|---|---:|---:|---:|---:|---:|
| BERT (original) | edited (752) | 0.400 | 0.444 | 0.495 | 0.484 | 0.291 |
| BERT (original) | context (3294) | 0.857 | 0.818 | 0.823 | 0.814 | 0.852 |
| (a) clean | edited (752) | 0.401 | 0.443 | 0.497 | 0.578 | 0.417 |
| (a) clean | context (3294) | 0.855 | 0.804 | 0.790 | 0.821 | 0.890 |
| (b) clean+noisy | edited (752) | 0.401 | 0.442 | 0.502 | 0.595 | 0.504 |
| (b) clean+noisy | context (3294) | 0.854 | 0.806 | 0.795 | 0.822 | 0.897 |

## Nemotron-PII, space

| Model | values | L0 | L1 | L2 | L3 | L4 |
|---|---|---:|---:|---:|---:|---:|
| BERT (original) | edited (520) | 0.430 | 0.470 | 0.500 | 0.448 | 0.292 |
| BERT (original) | context (3536) | 0.869 | 0.837 | 0.842 | 0.831 | 0.857 |
| (a) clean | edited (520) | 0.430 | 0.463 | 0.500 | 0.534 | 0.442 |
| (a) clean | context (3536) | 0.867 | 0.825 | 0.813 | 0.839 | 0.885 |
| (b) clean+noisy | edited (520) | 0.430 | 0.459 | 0.495 | 0.538 | 0.452 |
| (b) clean+noisy | context (3536) | 0.867 | 0.827 | 0.818 | 0.844 | 0.905 |

## Nemotron-PII, case

| Model | values | L0 | L1 | L2 | L3 | L4 |
|---|---|---:|---:|---:|---:|---:|
| BERT (original) | edited (1215) | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| BERT (original) | context (2892) | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| (a) clean | edited (1215) | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| (a) clean | context (2892) | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| (b) clean+noisy | edited (1215) | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| (b) clean+noisy | context (2892) | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |

## Nemotron-PII, punct

| Model | values | L0 | L1 | L2 | L3 | L4 |
|---|---|---:|---:|---:|---:|---:|
| BERT (original) | edited (26) | 0.865 | 0.832 | 0.830 | 0.830 | 0.783 |
| BERT (original) | context (3860) | 0.894 | 0.857 | 0.856 | 0.849 | 0.882 |
| (a) clean | edited (26) | 0.864 | 0.828 | 0.814 | 0.772 | 0.378 |
| (a) clean | context (3860) | 0.892 | 0.845 | 0.829 | 0.847 | 0.913 |
| (b) clean+noisy | edited (26) | 0.863 | 0.826 | 0.808 | 0.756 | 0.392 |
| (b) clean+noisy | context (3860) | 0.892 | 0.846 | 0.830 | 0.834 | 0.903 |

## Nemotron-PII, number

| Model | values | L0 | L1 | L2 | L3 | L4 |
|---|---|---:|---:|---:|---:|---:|
| BERT (original) | edited (979) | 0.594 | 0.581 | 0.548 | 0.385 | 0.120 |
| BERT (original) | context (2681) | 0.961 | 0.953 | 0.958 | 0.963 | 0.977 |
| (a) clean | edited (979) | 0.586 | 0.530 | 0.474 | 0.154 | -0.434 |
| (a) clean | context (2681) | 0.961 | 0.948 | 0.946 | 0.964 | 0.983 |
| (b) clean+noisy | edited (979) | 0.587 | 0.560 | 0.548 | 0.482 | 0.440 |
| (b) clean+noisy | context (2681) | 0.961 | 0.948 | 0.946 | 0.962 | 0.983 |

## Nemotron-PII, mixed

| Model | values | L0 | L1 | L2 | L3 | L4 |
|---|---|---:|---:|---:|---:|---:|
| BERT (original) | edited (1178) | 0.649 | 0.645 | 0.630 | 0.514 | 0.325 |
| BERT (original) | context (2921) | 0.941 | 0.924 | 0.921 | 0.908 | 0.910 |
| (a) clean | edited (1178) | 0.645 | 0.614 | 0.587 | 0.414 | 0.073 |
| (a) clean | context (2921) | 0.940 | 0.916 | 0.904 | 0.915 | 0.937 |
| (b) clean+noisy | edited (1178) | 0.645 | 0.630 | 0.626 | 0.593 | 0.556 |
| (b) clean+noisy | context (2921) | 0.940 | 0.917 | 0.905 | 0.912 | 0.940 |

## Gretel, typo

| Model | values | L0 | L1 | L2 | L3 | L4 |
|---|---|---:|---:|---:|---:|---:|
| BERT (original) | edited (1516) | 0.533 | 0.594 | 0.617 | 0.634 | 0.645 |
| BERT (original) | context (4018) | 0.855 | 0.833 | 0.836 | 0.856 | 0.897 |
| (a) clean | edited (1516) | 0.531 | 0.588 | 0.608 | 0.679 | 0.743 |
| (a) clean | context (4018) | 0.853 | 0.823 | 0.813 | 0.863 | 0.929 |
| (b) clean+noisy | edited (1516) | 0.530 | 0.585 | 0.610 | 0.685 | 0.783 |
| (b) clean+noisy | context (4018) | 0.852 | 0.823 | 0.815 | 0.861 | 0.936 |

## Gretel, space

| Model | values | L0 | L1 | L2 | L3 | L4 |
|---|---|---:|---:|---:|---:|---:|
| BERT (original) | edited (1239) | 0.598 | 0.651 | 0.658 | 0.627 | 0.607 |
| BERT (original) | context (4317) | 0.862 | 0.843 | 0.846 | 0.863 | 0.897 |
| (a) clean | edited (1239) | 0.596 | 0.645 | 0.652 | 0.684 | 0.747 |
| (a) clean | context (4317) | 0.860 | 0.833 | 0.824 | 0.871 | 0.926 |
| (b) clean+noisy | edited (1239) | 0.595 | 0.643 | 0.654 | 0.689 | 0.771 |
| (b) clean+noisy | context (4317) | 0.860 | 0.833 | 0.827 | 0.871 | 0.938 |

## Gretel, case

| Model | values | L0 | L1 | L2 | L3 | L4 |
|---|---|---:|---:|---:|---:|---:|
| BERT (original) | edited (2514) | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| BERT (original) | context (3155) | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| (a) clean | edited (2514) | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| (a) clean | context (3155) | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| (b) clean+noisy | edited (2514) | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| (b) clean+noisy | context (3155) | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |

## Gretel, punct

| Model | values | L0 | L1 | L2 | L3 | L4 |
|---|---|---:|---:|---:|---:|---:|
| BERT (original) | edited (1293) | 0.813 | 0.802 | 0.793 | 0.794 | 0.786 |
| BERT (original) | context (4081) | 0.867 | 0.840 | 0.842 | 0.866 | 0.917 |
| (a) clean | edited (1293) | 0.811 | 0.794 | 0.782 | 0.794 | 0.835 |
| (a) clean | context (4081) | 0.865 | 0.828 | 0.816 | 0.865 | 0.937 |
| (b) clean+noisy | edited (1293) | 0.810 | 0.793 | 0.780 | 0.782 | 0.796 |
| (b) clean+noisy | context (4081) | 0.865 | 0.828 | 0.817 | 0.859 | 0.936 |

## Gretel, number

| Model | values | L0 | L1 | L2 | L3 | L4 |
|---|---|---:|---:|---:|---:|---:|
| BERT (original) | edited (512) | 0.692 | 0.702 | 0.697 | 0.660 | 0.584 |
| BERT (original) | context (3690) | 0.956 | 0.949 | 0.953 | 0.964 | 0.979 |
| (a) clean | edited (512) | 0.689 | 0.675 | 0.640 | 0.543 | 0.432 |
| (a) clean | context (3690) | 0.956 | 0.945 | 0.942 | 0.964 | 0.985 |
| (b) clean+noisy | edited (512) | 0.689 | 0.692 | 0.693 | 0.732 | 0.770 |
| (b) clean+noisy | context (3690) | 0.956 | 0.945 | 0.942 | 0.963 | 0.985 |

## Gretel, mixed

| Model | values | L0 | L1 | L2 | L3 | L4 |
|---|---|---:|---:|---:|---:|---:|
| BERT (original) | edited (1896) | 0.783 | 0.803 | 0.804 | 0.790 | 0.771 |
| BERT (original) | context (3745) | 0.934 | 0.922 | 0.921 | 0.929 | 0.942 |
| (a) clean | edited (1896) | 0.782 | 0.795 | 0.789 | 0.782 | 0.783 |
| (a) clean | context (3745) | 0.932 | 0.915 | 0.906 | 0.931 | 0.959 |
| (b) clean+noisy | edited (1896) | 0.781 | 0.797 | 0.798 | 0.817 | 0.855 |
| (b) clean+noisy | context (3745) | 0.932 | 0.915 | 0.907 | 0.929 | 0.963 |
