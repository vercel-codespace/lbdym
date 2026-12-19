# RecSys Docs

How does a shop decide which two products to suggest before you type anything? Follow Alice through a sports shop to learn how recommendation systems work. The first three lessons require no programming.

1. [What is a recommendation system?](docs/intro.md) Learn what a click can tell us and why a shopper looking at shoes might get a watch recommendation.
2. [Make your first recommendations](docs/first-recommendations.mdx) Pick two products by hand, change a scoring rule and check your picks against Alice's later clicks.
3. [Follow a recommendation request](docs/request-walkthrough.md) See how a larger shop chooses five products from two million.

Continue with [the fundamentals](docs/fundamentals/collaborative-filtering.md), [how to measure results](docs/evaluation-and-serving/evaluation-metrics.md) or the [Python lab](docs/practical-tutorials/05-hands-on-mini-recsys.md). The lab uses only the Python standard library.

## Run the documentation site

The [Docusaurus](https://docusaurus.io/) site includes the interactive scoring exercise and a language selector. To run it locally, use Node.js 20 or newer.

### Installation

```bash
npm ci
```

### Local development

```bash
npm run start
```

This command starts a local development server and opens up a browser window. Most changes are reflected live without having to restart the server.

### Build

```bash
npm run build
```

This generates static files for all six languages in the `build` directory.

### Deployment

To deploy with SSH, run

```bash
USE_SSH=true npm run deploy
```

To deploy with your GitHub username, run

```bash
GIT_USER=<Your GitHub username> npm run deploy
```

If you are using GitHub Pages for hosting, this command is a convenient way to build the website and push to the `gh-pages` branch.
