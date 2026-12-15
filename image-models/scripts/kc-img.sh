#!/usr/bin/env bash
# kc-img.sh: text-to-image speed and memory bench on the RX 5700 XT 8 GB (vm, 16 GB RAM), 15 Dec 2026. Written by Claude Code.
# stable-diffusion.cpp release master-1247-bb5af6a (Vulkan, RADV). Safe-for-work prompts only (landscapes, still life).
# Usage: kc-img.sh <tag> <runs> <sd-cli args...>   (one config; each run is a fresh sd-cli process at 1024x1024)
# Holds /tmp/kc-gpu.lock; aborts at mem >= 95 C or junction >= 105 C; kills a run whose GTT use grows > 6 GiB over idle
# (memory spilling out of VRAM crashed llama.cpp on this card before); 15 s between runs; up to 3 retries for a crash in the first 30 s.
# START=n runs only runs n..<runs> (to refill a run that crashed). PSUFFIX is appended to every prompt (Kromoss LoRA tag).
set -uo pipefail
OUT=$HOME/bench/img-2026-12-15; mkdir -p "$OUT/raw" "$OUT/img"; exec > >(tee -a "$OUT/run.log") 2>&1
SD=$HOME/sdcpp/rel/sd-cli
PCI=/sys/bus/pci/devices/0000:01:00.0; H=$(ls -d $PCI/hwmon/hwmon* | head -1)
ABORT=$OUT/ABORT; rm -f "$ABORT"
exec 9>/tmp/kc-gpu.lock; flock -w 7200 9 || { echo "GPU busy (lock held)"; exit 1; }
log(){ echo "[$(date -u +%FT%TZ)] $*"; }
mib(){ echo $(( $(cat $PCI/$1) / 1048576 )); }
GTT_IDLE=$(mib mem_info_gtt_used); VRAM_IDLE=$(mib mem_info_vram_used)
P=("A quiet alpine lake at sunrise, pine forest on the shore, mist over the water, snow-capped mountains in the distance, landscape photograph"
   "Still life of a ceramic bowl of lemons and a glass carafe on a wooden table beside a window, soft daylight, oil painting"
   "A lighthouse on a rocky coast under a cloudy sky, waves breaking on the rocks, wide-angle landscape photograph")

# sensors, VRAM, GTT, RAM and sd-cli RSS every 1 s; per-run peaks in $OUT/.peak
watch(){ [ -s "$OUT/sensors.csv" ] || echo "t,edge,junction,mem,power_w,vram_mib,gtt_mib,memavail_mib,sd_rss_mib,tag" > "$OUT/sensors.csv"
  while :; do
    e=$(( $(cat $H/temp1_input)/1000 )); j=$(( $(cat $H/temp2_input)/1000 )); m=$(( $(cat $H/temp3_input)/1000 ))
    p=$(( $(cat $H/power1_average)/1000000 )); v=$(mib mem_info_vram_used); g=$(mib mem_info_gtt_used)
    a=$(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo)
    pid=$(pgrep -x sd-cli | head -1); r=0; [ -n "$pid" ] && r=$(awk '/VmHWM/{print int($2/1024)}' /proc/$pid/status 2>/dev/null || echo 0)
    echo "$(date -u +%s),$e,$j,$m,$p,$v,$g,$a,$r,$(cat $OUT/.tag 2>/dev/null)" >> "$OUT/sensors.csv"
    read -r pv pg pa pm pj pr < "$OUT/.peak" 2>/dev/null || { pv=0; pg=0; pa=999999; pm=0; pj=0; pr=0; }
    (( v > pv )) && pv=$v; (( g > pg )) && pg=$g; (( a < pa )) && pa=$a; (( m > pm )) && pm=$m; (( j > pj )) && pj=$j; (( r > pr )) && pr=$r
    echo "$pv $pg $pa $pm $pj $pr" > "$OUT/.peak"
    if [ $m -ge 95 ] || [ $j -ge 105 ]; then echo "mem=$m junction=$j" > "$ABORT"; pkill -x sd-cli; fi
    if [ $g -gt $(( GTT_IDLE + 6144 )) ]; then echo "$(date -u +%FT%TZ) gtt=$g idle=$GTT_IDLE" >> "$OUT/gtt-kills.txt"; pkill -x sd-cli; fi
    sleep 1; done; }
echo "0 0 999999 0 0 0" > "$OUT/.peak"
watch & WPID=$!
finish(){ kill $WPID 2>/dev/null; pkill -x sd-cli 2>/dev/null; sudo /usr/local/sbin/gpu-tune.sh apply >/dev/null && log "undervolt re-applied"; }
trap finish EXIT

[ -s "$OUT/meta.txt" ] || { echo "date: $(date -u +%FT%TZ)"; echo "kernel: $(uname -r)"; echo "mesa: $(dpkg -l mesa-vulkan-drivers | awk '/^ii/{print $3}')"
  echo "sd.cpp: $("$SD" --version 2>&1 | head -1), release zip sha256 $(cut -d' ' -f1 $HOME/sdcpp/release-sha256.txt)"
  echo "cpu: $(lscpu | awk -F: '/Model name/{gsub(/^ +/,"",$2);print $2}') ($(nproc) vCPU)"
  echo "ram: $(free -m | awk '/Mem:/{print $2}') MiB, swap: $(free -m | awk '/Swap:/{print $2}') MiB"
  echo "card: $(cat $PCI/subsystem_vendor):$(cat $PCI/subsystem_device) vbios $(cat $PCI/vbios_version), vram_total $(mib mem_info_vram_total) MiB"
  sed -n 1,9p $PCI/pp_od_clk_voltage; echo "power1_cap: $(( $(cat $H/power1_cap)/1000000 )) W"
  echo "idle: vram_mib $VRAM_IDLE gtt_mib $GTT_IDLE"; } > "$OUT/meta.txt"

tag=$1; runs=$2; shift 2
for i in $(seq "${START:-1}" "$runs"); do
  k=$(( (i-1) % 3 )); rt="$tag-r$i"
  for try in 1 2 3 4; do
    [ -e "$ABORT" ] && { log "ABORTED: $(cat $ABORT)"; exit 3; }
    sleep 15; echo "0 0 999999 0 0 0" > "$OUT/.peak"; echo "$rt" > "$OUT/.tag"
    log "[$rt] try $try seed $i prompt $k: $*"; t0=$(date +%s.%N)
    "$SD" "$@" -W 1024 -H 1024 -s "$i" -p "${P[$k]}${PSUFFIX:-}" -o "$OUT/img/$rt.png" -v < /dev/null > "$OUT/raw/$rt.log" 2>&1; rc=$?
    t1=$(date +%s.%N); sleep 1; read -r pv pg pa pm pj pr < "$OUT/.peak"
    wall=$(python3 -c "print(round($t1-$t0,1))")
    echo "$rt try=$try rc=$rc wall_s=$wall vram_peak_mib=$pv vram_idle_mib=$VRAM_IDLE gtt_peak_mib=$pg gtt_idle_mib=$GTT_IDLE memavail_min_mib=$pa sd_rss_peak_mib=$pr mem_temp_max=$pm junction_max=$pj" >> "$OUT/peaks.txt"
    if [ $rc -eq 0 ] && [ -s "$OUT/img/$rt.png" ]; then log "ok $rt wall ${wall}s vram $pv gtt $pg rss $pr"; break; fi
    cp "$OUT/raw/$rt.log" "$OUT/raw/$rt.try$try.fail.log"; log "FAILED $rt rc=$rc (wall ${wall}s)"
    python3 -c "import sys; sys.exit(0 if float('$wall') < 30 else 1)" || break   # retry only instant crashes
  done
done
log "DONE $tag"
