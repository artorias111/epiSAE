# epiSAE
Epistasis prediction of tightly linked loci with genomic Language Models. 

For alleles Alt ($A$) and Ref ($R$). Epistasis, $\epsilon$ is: 

$$\epsilon = y_{AA} + y_{RR} - y_{AR} - y_{RA}$$

$y$ is the regulatory activity (MPRA) of each two-locus haplotype. See [MPRA](https://doi.org/10.1101/gad.351800.124).
