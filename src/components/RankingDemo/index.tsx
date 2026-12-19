import {useId, useState} from 'react';
import styles from './styles.module.css';

type Labels = {
  gel: string;
  watch: string;
  shoes: string;
  vest: string;
  bonus: string;
  result: string;
};

export default function RankingDemo(labels: Labels) {
  const group = useId();
  const [bonus, setBonus] = useState(0);

  // Start in the original order on every render so ties always break the same way.
  const bob = 1;
  const carol = 2;
  const ranked = [
    {name: labels.gel, points: bob + carol, extra: 0},
    {name: labels.watch, points: carol, extra: 0},
    {name: labels.shoes, points: bob, extra: bonus},
    {name: labels.vest, points: bob, extra: 0},
  ]
    .map(item => ({...item, total: item.points + item.extra}))
    .sort((a, b) => b.total - a.total);

  return (
    <div className={styles.demo}>
      <fieldset className={styles.controls}>
        <legend>{labels.bonus}</legend>
        {[0, 1, 2, 3].map(value => (
          <label key={value}>
            <input
              type="radio"
              name={group}
              value={value}
              checked={bonus === value}
              onChange={() => setBonus(value)}
            />
            +{value}
          </label>
        ))}
      </fieldset>
      <ol className={styles.ranking}>
        {ranked.map(({name, points, extra, total}) => (
          <li key={name}>
            <span>{name}</span>
            <span className={styles.track} aria-hidden="true">
              <span style={{width: `${points * 25}%`}} />
              <span className={styles.extra} style={{width: `${extra * 25}%`}} />
            </span>
            <span className={styles.score}>
              {extra > 0 && `${points} + ${extra} = `}
              <strong>{total}</strong>
            </span>
          </li>
        ))}
      </ol>
      <div role="status" aria-atomic="true" className={styles.result}>
        {labels.result}
        <strong>{ranked[0].name} → {ranked[1].name}</strong>
      </div>
    </div>
  );
}
