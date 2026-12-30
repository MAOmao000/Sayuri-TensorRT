#!/bin/bash

function usage()
{
    echo "usage: -h, --help          | dump this verbose"
    echo "usage: -n, --no-loop       | execute the code only once"
    echo "usage: -c, --config <path> | self-paly setting file path"
    echo "usage: -g, --gpu <int>     | select the specific GPU(s) device"
    echo "usage: -k, --kill <path>   | kill file path"
    exit 1
}

function gather_gpu()
{
    if [ "$GPU_LIST" = "" ]; then
        GPU_LIST=$(echo $(nvidia-smi -L | wc -l) | awk '{for(i=0;i<$1;i++)printf "%d ",i}')
    fi

    NUM_GPUS=0
    for i in $GPU_LIST; do NUM_GPUS=$((NUM_GPUS + 1)); CUDA_DEVICES+="$i,"; GPU_FLAG+="-g $i " ; done
    CUDA_DEVICES=${CUDA_DEVICES::-1}
    GPU_FLAG=${GPU_FLAG::-1}
}

function main_loop()
{
    if ! [ -f $CONFIG_FILE ]; then
        echo "The engine config file does not exist. Exit!"
        exit 1
    fi

    gather_gpu
    mkdir -p $SELFPLAY_DIR
    mkdir -p $WEIGHTS_DIR

    # Extract base seed from config file (defaults to -1 if not specified)
    BASE_SEED=$(grep -E '^[[:space:]]*--seed[[:space:]]+' "$CONFIG_FILE" | tail -n 1 | awk '{print $2}' | tr -d '\r')
    if [ -z "$BASE_SEED" ]; then
        BASE_SEED=-1
    fi

    while true
    do
        # Stop the loop if we find the kill file.
        if [ -f $KILL_FILE ]; then
            echo "Find the kill file. Stop the self-play loop."
            break
        fi

        # Compute deterministic seed based on existing generated chunks (supports resume & avoids duplicates)
        SEED_ARG=""
        if [ "$BASE_SEED" -ge 0 ]; then
            EXISTING_CHUNKS=$(find "$SELFPLAY_DIR" -type f 2>/dev/null | wc -l)
            CURRENT_SEED=$((BASE_SEED + EXISTING_CHUNKS * 100))
            SEED_ARG="--seed $CURRENT_SEED"
        fi

        # Do the self-play.
        ENGINE_PLAY_CMD="./sayuri --mode selfplay --config $CONFIG_FILE"
        ENGINE_PLAY_CMD="$ENGINE_PLAY_CMD $GPU_FLAG"
        ENGINE_PLAY_CMD="$ENGINE_PLAY_CMD --target-directory $SELFPLAY_DIR"
        ENGINE_PLAY_CMD="$ENGINE_PLAY_CMD --weights-dir $WEIGHTS_DIR"
        if [ -n "$SEED_ARG" ]; then
            ENGINE_PLAY_CMD="$ENGINE_PLAY_CMD $SEED_ARG"
        fi

        echo $ENGINE_PLAY_CMD
        $ENGINE_PLAY_CMD

        sleep 1

        if (($EXECUTE_LOOP == 0)); then
            break
        fi
    done
}

source ./default_param.sh

while :; do
    case $1 in
        -h|--help) shift; usage
        ;;
        -n|--no-loop) EXECUTE_LOOP=0
        ;;
        -c|--config) shift; CONFIG_FILE=$1
        ;;
        -g|--gpu) shift; GPU_LIST="$GPU_LIST $1";
        ;;
        -k|--kill) shift; KILL_FILE=$1;
        ;;
        "") break
        ;;
        *) echo "Unknown argument: $1"; usage
        ;;
    esac
    shift
done

main_loop
