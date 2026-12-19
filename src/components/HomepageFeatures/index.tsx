import type {ReactNode} from 'react';
import clsx from 'clsx';
import Link from '@docusaurus/Link';
import Translate from '@docusaurus/Translate';
import Heading from '@theme/Heading';
import styles from './styles.module.css';

type FeatureItem = {
  title: ReactNode;
  to: string;
  description: ReactNode;
};

const FeatureList: FeatureItem[] = [
  {
    title: (
      <Translate id="homepage.features.exercise.title">
        Pick two products
      </Translate>
    ),
    to: '/docs/first-recommendations',
    description: (
      <Translate id="homepage.features.exercise.description">
        Use a few clicks to recommend running gear to Alice. Change one rule
        and watch the order change.
      </Translate>
    ),
  },
  {
    title: (
      <Translate id="homepage.features.walkthrough.title">
        From two million to five
      </Translate>
    ),
    to: '/docs/request-walkthrough',
    description: (
      <Translate id="homepage.features.walkthrough.description">
        Follow a request through a larger shop. Find out why socks that
        scored fourth appear second on the screen.
      </Translate>
    ),
  },
  {
    title: (
      <Translate id="homepage.features.evaluation.title">
        Were the picks useful?
      </Translate>
    ),
    to: '/docs/evaluation-and-serving/evaluation-metrics',
    description: (
      <Translate id="homepage.features.evaluation.description">
        Check the recommendations against what Alice clicked the following week.
        Learn what those clicks can and can’t tell you.
      </Translate>
    ),
  },
];

function Feature({title, to, description}: FeatureItem) {
  return (
    <div className={clsx('col col--4')}>
      <div className="padding-horiz--md padding-vert--md">
        <Heading as="h3">
          <Link to={to}>{title}</Link>
        </Heading>
        <p>{description}</p>
      </div>
    </div>
  );
}

export default function HomepageFeatures(): ReactNode {
  return (
    <section className={styles.features}>
      <div className="container">
        <div className="row">
          {FeatureList.map((props, idx) => (
            <Feature key={idx} {...props} />
          ))}
        </div>
      </div>
    </section>
  );
}
