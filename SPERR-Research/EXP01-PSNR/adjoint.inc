// Transpose the four synthesis lifting updates in reverse order. Boundary
// samples receive both contributions when symmetric extension aliases them.
if(lab::transpose_synthesis){
  const size_t n=len/2, m=len-n;
  auto* e=signal;
  auto* o=e+m;
  auto scatter_odd=[&](double w){
    for(size_t j=0;j<n;++j){
      e[j]-=w*o[j]; e[std::min(j+1,m-1)]-=w*o[j];
    }
  };
  auto scatter_even=[&](double w){
    for(size_t j=0;j<m;++j){
      o[j?j-1:0]-=w*e[j]; o[std::min(j,n-1)]-=w*e[j];
    }
  };
  scatter_odd(ALPHA);
  scatter_even(BETA);
  scatter_odd(GAMMA);
  scatter_even(DELTA);
  for(size_t i=0;i<m;++i)e[i]*=INV_EPSILON;
  for(size_t i=0;i<n;++i)o[i]*=-EPSILON;
  return;
}
