#!/usr/bin/env bash

_twist_completions() {
    local cur prev cmd subcmds opts
    COMPREPLY=()
    cur="${COMP_WORDS[COMP_CWORD]}"
    prev="${COMP_WORDS[COMP_CWORD-1]}"
    cmd="${COMP_WORDS[1]}"

    subcmds="build initialize initialize-pulse solve continuation hopf two-param postprocess visualize gui info tools import simulate local-continuation pulse"

    # 1. Complete the first argument (subcommands or top-level flags)
    if [[ ${COMP_CWORD} -eq 1 ]]; then
        if [[ ${cur} == -* ]]; then
            COMPREPLY=( $(compgen -W "-h --help -v --version" -- "${cur}") )
        else
            COMPREPLY=( $(compgen -W "${subcmds}" -- "${cur}") )
        fi
        return 0
    fi

    # 2. Complete options based on the specific subcommand
    case "${cmd}" in
        build)
            opts="-h --help -c --compiler -s --source-only"
            ;;
        initialize)
            opts="-h --help -p --parameter-set --time-ode --time-pde --stim-time --stim-dur --stim-amp --num-space -m --method -d --display-start-and-end -r --refine-rest-state -o --stop-at-ode --ncol --geps --steady-tol --rtol --atol --min-nodes --max-nodes --no-adapt -c --center-wave --max-steps --max-time --init-speed --nthreads -v --verbose -q --quiet"
            ;;
        solve)
            opts="-h --help --parameter-set --from-data --solve-init --standing-wave --ncol --nthreads --linear-solver --solve-tol --solve-geps --solve-min-damp --solve-max-iter --solve-nadapt --solve-min-nodes --solve-max-nodes -q --solve-quietly --plot-after-solve-init --plot-dense --spectrum --essential-spectrum --essential-spectrum-filter --spectrum-strategy --subspace --subspace-size --subspace-sigma --simulate --simulate-adaptive-mesh --simulate-nspace --simulate-nsample --simulate-nloops --simulate-time --simulate-xeps --simulate-animate --simulate-method --simulate-save-path --add-bumps --simulate-vscale --replace-existing-initial-guess"
            ;;
        continuation)
            opts="-h --help --parameter-set --from-data --resume -f --forward -b --backward --standing-wave --allow-speed-sign-change -p --parameter --ds --dsmin --dsmax --parmin --parmax --solve-init --ncol --nthreads --linear-solver --solve-tol --solve-geps --solve-min-damp --solve-max-iter --solve-nadapt --solve-min-nodes --solve-max-nodes -q --solve-quietly -t --tag --prefix --branch-name --add-bumps"
            ;;
        hopf)
            opts="-h --help --from-data --resume --parameter-set -p --parameter --parmin --parmax --ds --dsmin --dsmax --geps --ncol --ncol-time --nt --min-nodes --max-nodes --min-nt --max-nt --no-adapt --max-steps --nthreads --precond --outer-solver --local-solver --gmres-dim --windows --direct-lag --recycle-k -v --verbose -t --tag --prefix --branch-name"
            ;;
        two-param)
            opts="-h --help --from-data --resume --parameter-set --type --param1 --param2 --p1min --p1max --p2min --p2max -f --forward -b --backward --ds --dsmin --dsmax --max-steps --solve-tol --solve-geps --solve-min-damp --solve-max-iter --min-nodes --max-nodes --no-adapt --gamma --allow-speed-sign-change --no-codim2 --nthreads -t --tag --prefix --branch-name -v --verbose -q --quiet"
            ;;
        postprocess)
            opts="-h --help -s --spectrum -f --floquet -w --which -b --bifurcations -l --length --branch --spectrum-strategy --less-memory --force --skip-existing"
            ;;
        visualize)
            opts="-h --help -b --branch --l2 --apd --amplitude --period --speed-extrema --individual --no-stability --actual-spatial-period --center-wave --hide-bifurcation-points --print-rc-file --dashed-unstable --apply-transforms --stability-legend --apd-value --apd-thresh --apd-sample --dispersion-mode --rc-file --save --spatial-period-units --wave-speed-units --wave-profile-units --dispersion-labels --fixed-solutions --starting-extents --stable-color --unstable-color"
            ;;
        gui)
            opts="-h --help"
            if [[ ${cur} != -* ]]; then
                COMPREPLY=( $(compgen -f -- "${cur}") )
                return 0
            fi
            ;;
        info)
            opts="-h --help -l --length -s --spectrum -i --indices -p --show-params -m --print-meta-data -w --which-params -f --filter-solution-types -b --branch --hopf-branch --floquet"
            ;;
        tools)
            opts="-h --help -b --branch --add-branch --branch-name --remove-branch --rename-branch --upgrade -i --indices -p --prune -r --reverse -a --append -n --insert -f --flip-direction -x --export-to -s --solution-to-export -o --export-path --refine-between --refine-ds"
            ;;
        import)
            opts="-h --help -p --parameter-set -f --file-type -c --wave-speed --derivatives-included"
            ;;
        simulate)
            opts="-h --help -b --branch --adaptive-mesh --nspace --nsample --nloops --time --xeps --animate --method --save-data --vscale --atol --rtol --nthreads --colorbar --apply-transforms --hide-ticks --with-initial-profile --rc-file --colorbar-label --xlabel --ylabel --save-fig --profile-ylabel"
            ;;
        local-continuation)
            opts="-h --help --parameter-set --set --init-state --twave-coords --wave-speed --from-data --limit-cycle --from-sim --sim-time --transient-time --follow-hopf --follow-pd --follow-bp --auto --max-depth -f --forward -b --backward -p --parameter --ds --dsmin --dsmax --parmin --parmax --max-steps --newton-tol --max-newton-iter --no-refine-init --ncol --nnodes --min-nodes --max-nodes --geps --no-adapt --hopf-amp --max-period --min-period --no-floquet -t --tag --prefix -o --output --info --plot --save -v --verbose -q --quiet"
            ;;
        initialize-pulse)
            opts="-h --help -p --parameter-set --from-data -m --method --time-ode --stim-time --stim-dur --stim-amp --num-space --ncol --geps --steady-tol --rtol --atol --min-nodes --max-nodes --no-adapt --max-steps --max-time --init-speed -r --refine-rest-state --domain-length --pulse-ncol --rest-state --rest-from-endpoints --no-center --eps --eps0 --eps1 --eps-rel --fixed-length --solve-tol --solve-geps --solve-min-damp --solve-max-iter --solve-nadapt --solve-min-nodes --solve-max-nodes --nthreads -o --output --plot --plot-dense -v --verbose -q --quiet"
            ;;
        pulse)
            opts="-h --help --parameter-set --from-data --rest-state --rest-from-endpoints --no-center --eps --eps0 --eps1 --eps-rel --fixed-length --standing-wave --solve-only --plot --plot-dense --spectrum -f --forward -b --backward --allow-speed-sign-change -p --parameter --ds --dsmin --dsmax --parmin --parmax --max-steps --ncol --solve-tol --solve-geps --solve-min-damp --solve-max-iter --solve-nadapt --solve-min-nodes --solve-max-nodes --nthreads -q --solve-quietly -v --verbose -t --tag --prefix"
            ;;
        *)
            opts=""
            ;;
    esac

    # 3. Restrict completion strictly to the defined flags/options
    if [[ ${cur} == -* ]] || [[ -z ${cur} ]]; then
        COMPREPLY=( $(compgen -W "${opts}" -- "${cur}") )
    fi

    return 0
}

# Register the completion function (with default file completion disabled)
complete -F _twist_completions twist
complete -o default -f -X '!*.@(h5|hdf5|json)' twist-gui
