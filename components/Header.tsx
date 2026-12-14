import Image from "next/image";

/** Logo at the left. No bar: the page's own ground, or the camera picture, shows through. */
export default function Header() {
  return (
    <header className="header">
      <div className="header__logo">
        <Image src="/images/logo.png" alt="Milka Boo" width={144} height={225} priority />
      </div>
    </header>
  );
}
