#!/bin/bash

source ./timing_lib.sh

for total_layers in 3 4 5; do
    timing_csv="${TIMING_ROOT}/L${total_layers}_overall.csv"
    timed "train_custom_L${total_layers}" -- bash train_custom.sh $total_layers 10
done