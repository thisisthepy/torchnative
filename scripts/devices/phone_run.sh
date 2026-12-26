#!/system/bin/sh
# ON the phone: run.sh <log> <command...> : every run goes through here.
# A second process looks every 50 ms and kills the run when MemAvailable is below FLOOR (900 MB, not lower),
# when the run holds more than CAP MB (anonymous + swapped; for a run that is to be small), or when the battery is above 43 C.
# The run starts once the battery is at or below START tenths of a degree (default 365), waiting at most 20 min.
L=$1; shift; G=$L.guard; FLOOR=${FLOOR:-900}; [ $FLOOR -lt 900 ] && FLOOR=900; CAP=${CAP:-6000}; START=${START:-365}
avail() { while read k v u; do [ "$k" = MemAvailable: ] && { A=$((v / 1024)); return; }; done < /proc/meminfo; A=0; }
heat() { H=$(dumpsys battery | grep '^  temperature' | tr -dc 0-9); }
# kills a process and all it has started: a benchmark under a shell would live on and keep its memory
stop() { local kids="$(ps -A -o PID,PPID | awk -v p=$1 '$2 == p {print $1}')" c; kill -9 $1; for c in $kids; do stop $c; done; }
i=0; heat; while [ ${H:-999} -gt $START ] && [ $i -lt 120 ]; do sleep 10; heat; i=$((i+1)); done
[ ${H:-999} -gt $START ] && { echo "GUARD not started: battery $H" >> $L; exit 1; }
avail; [ $A -lt $((FLOOR + 400)) ] && { echo "GUARD not started: $A MB available" >> $L; exit 1; }
B=$A; "$@" >> $L 2>&1 & pid=$!
( low=99999; most=0; n=0
  while [ -d /proc/$pid ]; do
    avail; a=0; s=0; while read k v u; do case $k in RssAnon:) a=$v;; VmSwap:) s=$v; break;; State:) [ "$v" = Z ] && break 2;; esac; done < /proc/$pid/status 2>/dev/null
    h=$(((a + s) / 1024)); [ $h -gt $most ] && most=$h; [ $A -lt $low ] && low=$A
    w=; [ $A -lt $FLOOR ] && w="available $A MB"; [ $h -gt $CAP ] && w="holds $h MB"
    n=$((n+1)); [ $((n % 100)) -eq 0 ] && { heat; [ ${H:-0} -gt 430 ] && w="battery $H"; }
    echo "least available $low MB, most held $most MB" > $G
    [ -n "$w" ] && { stop $pid; echo "KILLED: $w" >> $G; break; }
    sleep 0.05
  done ) & g=$!
taskset -p 0f $g > /dev/null 2>&1
wait $pid; rc=$?; wait $g; heat; echo "GUARD rc=$rc, available before $B MB, $(cat $G | tr '\n' ' '), battery at end $H" >> $L; rm -f $G; exit $rc
