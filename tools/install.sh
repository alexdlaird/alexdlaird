#!/usr/bin/env bash

if [[ "$(uname -s)" == "Darwin" ]]; then
  if ! xcode-select -p >/dev/null 2>&1; then
    echo "--> Installing Xcode command line tools"
    touch /tmp/.com.apple.dt.CommandLineTools.installondemand.in-progress
    COMMAND_LINE_TOOLS_LABEL=$(softwareupdate -l 2>/dev/null | sed -n 's/^\* Label: \(Command Line Tools.*\)/\1/p' | sort -V | tail -n1)
    if [[ -n "$COMMAND_LINE_TOOLS_LABEL" ]]; then
      sudo softwareupdate -i "$COMMAND_LINE_TOOLS_LABEL" --verbose
    fi
    rm -f /tmp/.com.apple.dt.CommandLineTools.installondemand.in-progress
    if ! xcode-select -p >/dev/null 2>&1; then
      echo "!!> Command Line Tools install failed; run 'xcode-select --install' and rerun"
      exit 1
    fi
  fi

  # Accept the Xcode license so git and brew don't prompt for "agree"
  if [[ "$(xcode-select -p)" == *.app/* ]] && ! xcodebuild -license check >/dev/null 2>&1; then
    sudo xcodebuild -license accept
  fi
fi

mkdir -p "$HOME/Developer"
PROFILE_DIR="$HOME/Developer/alexdlaird"

if [ -d "$PROFILE_DIR" ]; then
  git -C "$PROFILE_DIR" fetch
  git -C "$PROFILE_DIR" pull
else
  git clone git@github.com:alexdlaird/alexdlaird.git "$PROFILE_DIR"
fi

. "$PROFILE_DIR/tools/init/dev-init-system"

. "$PROFILE_DIR/tools/lib/rc-pyenv.sh"

python "$PROFILE_DIR/tools/bin/dev-repos-init"

if [ -d "$HOME/Developer/private-dev/servers/cortex/finetune" ]; then
  ln -snf "$HOME/Developer/cortex/finetune" "$HOME/Developer/private-dev/servers/cortex/finetune/engine"
fi
if [ -d "$HOME/Developer/private-dev/servers/cortex/rag" ]; then
  ln -snf "$HOME/Developer/cortex/rag" "$HOME/Developer/private-dev/servers/cortex/rag/engine"
fi

exec zsh
