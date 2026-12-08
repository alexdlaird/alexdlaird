## My Release Pipeline

Two tools I built that make up the robust release and deploy pipeline behind my projects:

- [shipshape ⚓](https://github.com/alexdlaird/shipshape) - Composable GitHub Actions that release and deploy my projects, end-to-end
- [bosun 🪢](https://github.com/alexdlaird/fastlane-plugin-bosun) - A `fastlane` plugin that safely ships my apps to the App Store and Google Play

## Useful Dev Tools

Some of my favorite tools 🔧 that I use for development include:

- [IntelliJ](https://www.jetbrains.com/idea/download) - IDE
- [iTerm](https://iterm2.com/downloads.html) - A better terminal
- [GitHub Desktop](https://desktop.github.com/download/) - Git client
- [Sublime Text](https://www.sublimetext.com/download) - Simple text editor
- [Docker](https://www.docker.com/products/docker-desktop/) - Container development
- [Postman](https://www.postman.com/downloads/) - API client
- [FileZilla](https://filezilla-project.org/) - FTP client
- [Sequel Ace](https://sequel-ace.com/) - SQL database management

## Useful Terminal Tools

I use this provisioning 🚀 script to set up new Unix-based development environments 💻 for myself. Everyone's preferences
are different, but feel free to use it as a starting point for your own 🐣!

```
/bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/alexdlaird/alexdlaird/refs/heads/main/tools/install.sh)"
```

Some of my favorite terminal packages that `install.sh` sets up include:

- [`prezto`](https://github.com/sorin-ionescu/prezto?tab=readme-ov-file#installation) - Framework for `zsh`
- [`brew`](https://brew.sh/) - macOS package manager
- [`pyenv`](https://github.com/pyenv/pyenv?tab=readme-ov-file#installation) - Manage Python versions
- [`jenv`](https://github.com/jenv/jenv?tab=readme-ov-file#11-installing-jenv) - Manage Java versions
- [`nvm`](https://github.com/nvm-sh/nvm) - Manage Node versions
- [`fvm`](https://github.com/leoafarias/fvm) - Manage Flutter versions
- [`autoenv`](https://github.com/hyperupcall/autoenv?tab=readme-ov-file#installation-automated) - Source `.env` files
- [`aws`](https://aws.amazon.com/cli/) - AWS CLI
- [`terraform`](https://developer.hashicorp.com/terraform/tutorials/cli) - Terraform CLI
- [`tmux`](https://github.com/tmux/tmux) - Multiplex terminals
- [`vim`](https://www.vim.org/) - Terminal text editor

## Local AI Tooling

I run a local model, [`cortex 🤖`](https://github.com/alexdlaird/cortex), on a GPU box provisioned with
[`dev-init-ai`](https://github.com/alexdlaird/alexdlaird/blob/main/tools/init/dev-init-ai), and drive it with Claude Code
through [`claude-local`](https://github.com/alexdlaird/alexdlaird/blob/main/tools/lib/rc-claude-local.sh), with
[opencode](https://opencode.ai) through
[`opencode.json`](https://github.com/alexdlaird/alexdlaird/blob/main/tools/lib/opencode.json), or both;
[`dev-init-ai-client`](https://github.com/alexdlaird/alexdlaird/blob/main/tools/init/dev-init-ai-client) asks which.
Feel free to check out the setup if you're interested in something similar!

Happy coding!
